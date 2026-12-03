"""Frozen-translator READ10 policy supervised by full-context candidate regret."""
import argparse
import copy
import json
import math
import random
from contextlib import ExitStack
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

import utils
from adaptive_read_write import encoder_context, fingerprint, loader
from chunk_waitk import write_budget
from divergence_policy import decode_state
from future_context import load_unisign_checkpoint
from grpo_read_write import summarize
from models import Uni_Sign
from streaming_eval import PreviousOutputBias, chunk_endpoints, commit_tokens, decode_text
from transformers import LogitsProcessorList
from train_read_write_policy import score_record

METHOD = 'CandidateRegretReadiness-v1'
FEATURE_METHODS = dict(full=METHOD, decoder='CandidateRegretReadiness-decoder-only-v1')
READINESS_FPS = {'CSL_Daily': 30., 'How2Sign': 30., 'PHOENIX14T': 25.}
RISK_METHOD = 'ReferenceErrorReduction-decoder-only-v1'
GAIN_METHODS = dict(reference_risk=RISK_METHOD, brier_gain='ReferenceBrierGain-decoder-only-v1')
BRIER_TIME_METHOD = 'ReferenceBrierGain-TimeEncoding-v1'
BRIER_TRANSFORMER_METHOD = 'ReferenceBrierGain-REINA-Transformer2x512-v1'
BRIER_TRANSFORMER_TIME_METHOD = 'ReferenceBrierGain-REINA-Transformer2x512-TimeEncoding-v1'
BRIER_CROSS_METHOD = 'ReferenceBrierGain-CrossAttention-v1'
BRIER_CROSS_TIME_METHOD = 'ReferenceBrierGain-CrossAttention-TimeEncoding-v1'
RISK_CASES = ('both_correct', 'prefix_wrong_full_correct', 'prefix_correct_full_wrong', 'both_wrong')


@torch.no_grad()
def reference_error_reduction(prefix_logits, full_logits, reference):
    if (prefix_logits.ndim != 3 or prefix_logits.shape != full_logits.shape
            or reference.shape != prefix_logits.shape[:2]):
        raise ValueError('Risk supervision requires aligned logits and reference tokens')
    candidate, teacher = prefix_logits.argmax(-1), full_logits.argmax(-1)
    prefix_wrong, full_wrong = candidate.ne(reference), teacher.ne(reference)
    return prefix_wrong.float() - full_wrong.float(), candidate, teacher


@torch.no_grad()
def reference_brier_gain(prefix_logits, full_logits, reference):
    if (prefix_logits.ndim != 3 or prefix_logits.shape != full_logits.shape
            or reference.shape != prefix_logits.shape[:2]):
        raise ValueError('Brier supervision requires aligned logits and reference tokens')
    prefix, full = prefix_logits.float().softmax(-1), full_logits.float().softmax(-1)
    # Sum over the entire vocabulary; the two constant +1 terms cancel.
    gain = (prefix.square().sum(-1) - full.square().sum(-1)
            - 2 * (prefix.gather(-1, reference[..., None])
                   - full.gather(-1, reference[..., None])).squeeze(-1))
    return gain, prefix_logits.argmax(-1), full_logits.argmax(-1)


def policy_loss(scores, labels, args):
    if getattr(args, 'policy_supervision', 'candidate') in GAIN_METHODS:
        if scores.shape != labels.shape or not scores.numel():
            raise ValueError('Risk scores and labels must be matching nonempty tensors')
        return F.mse_loss(scores, labels.detach())
    return readiness_loss(scores, labels, getattr(args, 'hard_example_alpha', 0.))


def risk_calibration(scores, labels):
    scores, labels = torch.tensor(scores), torch.tensor(labels)
    if scores.shape != labels.shape or not scores.numel() or not torch.isfinite(scores).all():
        raise ValueError('Calibration requires finite, matching, nonempty scores and labels')
    boundaries = [-.1, 0., .01, .025, .05, .075, .1, .15, .2, .3, .5, 1.]
    bins = torch.bucketize(scores, torch.tensor(boundaries), right=False)
    rows = []
    for i in range(len(boundaries)+1):
        valid = bins == i
        if valid.any():
            rows.append(dict(lower_exclusive=None if i == 0 else boundaries[i-1],
                upper_inclusive=boundaries[i] if i < len(boundaries) else None,
                count=int(valid.sum()), prediction_mean=float(scores[valid].mean()),
                observed_mean=float(labels[valid].mean())))
    return dict(positions=len(labels), mse=float((scores-labels).square().mean()),
                zero_predictor_mse=float(labels.square().mean()), bins=rows)


def readiness_loss(scores, labels, hard_example_alpha=0.):
    if not math.isfinite(hard_example_alpha) or hard_example_alpha < 0:
        raise ValueError('hard_example_alpha must be finite and nonnegative')
    if scores.shape != labels.shape or scores.numel() == 0:
        raise ValueError('Scores and labels must have matching nonempty shapes')
    if hard_example_alpha == 0:
        return F.binary_cross_entropy_with_logits(scores, labels)
    weights = 1 + hard_example_alpha * (scores.sigmoid().detach() - labels.detach()).abs()
    losses = F.binary_cross_entropy_with_logits(scores, labels, reduction='none')
    return (weights * losses).sum() / weights.sum()


def candidate_readiness(prefix_logits, full_logits):
    if prefix_logits.shape != full_logits.shape or prefix_logits.ndim != 3:
        raise ValueError('Teacher and student must use identical histories and vocabulary')
    candidate = prefix_logits.float().argmax(-1)
    teacher = full_logits.float().log_softmax(-1)
    regret = teacher.amax(-1) - teacher.gather(-1, candidate[..., None]).squeeze(-1)
    return (-regret).exp().detach(), candidate


@torch.no_grad()
def policy_supervision(prefix_logits, full_logits, mode='candidate', topk=5):
    support, candidate = candidate_readiness(prefix_logits, full_logits)
    if mode == 'candidate':
        return support, candidate
    prefix, full = prefix_logits.float(), full_logits.float()
    if mode in ('candidate_js', 'support_js'):
        a = prefix.softmax(-1).gather(-1, candidate.unsqueeze(-1)).squeeze(-1)
        b = full.softmax(-1).gather(-1, candidate.unsqueeze(-1)).squeeze(-1)
        def entropy(p):
            # xlogy implements the entropy convention 0*log(0)=0 exactly.
            return -(torch.special.xlogy(p, p) + torch.special.xlogy(1-p, 1-p)) / math.log(2)
        divergence = entropy((a+b)/2) - (entropy(a)+entropy(b))/2
        divergence = divergence.clamp(0., 1.)
        if mode == 'support_js':
            return support * (1 - .5 * divergence), candidate
        return 1-divergence, candidate
    if mode == 'distribution':
        similarity = F.cosine_similarity(prefix.softmax(-1), full.softmax(-1), dim=-1)
        return similarity.clamp(0., 1.), candidate
    if mode != 'competition' or not isinstance(topk, int) or topk < 2:
        raise ValueError('Unknown supervision or competition topk<2')
    k = min(topk, prefix.shape[-1])
    competitors = torch.cat([prefix.topk(k, dim=-1).indices, full.topk(k, dim=-1).indices], dim=-1)
    # Keep each competing token once in the union, excluding the current candidate.
    duplicates = competitors.unsqueeze(-1).eq(competitors.unsqueeze(-2)).tril(-1).any(-1)
    valid = competitors.ne(candidate.unsqueeze(-1)) & ~duplicates
    current = (prefix.gather(-1, candidate.unsqueeze(-1)) - prefix.gather(-1, competitors)).sigmoid()
    teacher = (full.gather(-1, candidate.unsqueeze(-1)) - full.gather(-1, competitors)).sigmoid()
    change = ((current - teacher).abs() * valid).sum(-1) / valid.sum(-1).clamp_min(1)
    return support * (1 - change), candidate


class ReadinessGate(nn.Module):
    def __init__(self, width, feature_mode='full'):
        super().__init__()
        if feature_mode not in FEATURE_METHODS:
            raise ValueError('Unknown readiness feature mode')
        self.feature_mode = feature_mode
        self.method = FEATURE_METHODS[feature_mode]
        inputs = width if feature_mode == 'decoder' else 2 * width + 4
        self.net = nn.Sequential(nn.Linear(inputs, 128), nn.GELU(), nn.Linear(128, 1))

    def forward(self, features):
        return self.net(features.float()).squeeze(-1)


class CrossAttentionReadinessGate(nn.Module):
    feature_mode = 'decoder'
    policy_arch = 'cross_attention'

    def __init__(self, width):
        super().__init__()
        self.decoder = nn.TransformerDecoderLayer(width, 4, 4*width, dropout=.1, batch_first=True)
        self.head = nn.Sequential(nn.Linear(width, width), nn.Tanh(), nn.Linear(width, 1))

    def forward(self, features, valid=None):
        hidden, memory, memory_valid = features['decoder'], features['memory'], features['memory_valid']
        if (hidden.ndim != 3 or memory.ndim != 3 or hidden.shape[0] != memory.shape[0]
                or hidden.shape[-1] != memory.shape[-1] or memory_valid.shape != memory.shape[:2]
                or memory_valid.dtype != torch.bool or not memory_valid.any(-1).all()):
            raise ValueError('Cross-attention requires aligned prefix memory and valid source masks')
        causal = torch.ones(hidden.shape[1], hidden.shape[1], device=hidden.device, dtype=torch.bool).triu(1)
        hidden = self.decoder(hidden.float(), memory.float(), tgt_mask=causal,
                              tgt_key_padding_mask=None if valid is None else ~valid,
                              memory_key_padding_mask=~memory_valid)
        return self.head(hidden).squeeze(-1)


class TransformerReadinessGate(nn.Module):
    feature_mode = 'decoder'

    def __init__(self, width):
        super().__init__()
        self.projection = nn.Linear(width, 512)
        # Original REINA dimensions; dropout/ReLU/post-norm follow our existing REINA adaptation.
        layer = nn.TransformerEncoderLayer(512, 4, 2048, dropout=.1, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.output = nn.Linear(512, 1)

    def forward(self, features):
        length = features.shape[1]
        causal = torch.ones(length, length, device=features.device, dtype=torch.bool).triu(1)
        hidden = self.encoder(self.projection(features.float()), mask=causal)
        return self.output(hidden).squeeze(-1)


def make_policy(width, args):
    if getattr(args, 'policy_arch', 'mlp') == 'cross_attention':
        policy = CrossAttentionReadinessGate(width)
        policy.method = BRIER_CROSS_TIME_METHOD if getattr(args, 'time_encoding', False) else BRIER_CROSS_METHOD
    elif getattr(args, 'policy_arch', 'mlp') == 'transformer':
        policy = TransformerReadinessGate(width)
        policy.method = BRIER_TRANSFORMER_TIME_METHOD if getattr(args, 'time_encoding', False) else BRIER_TRANSFORMER_METHOD
    else:
        policy = ReadinessGate(width, args.policy_features)
        if args.policy_supervision in GAIN_METHODS:
            policy.method = GAIN_METHODS[args.policy_supervision]
        if getattr(args, 'time_encoding', False):
            policy.method = BRIER_TIME_METHOD
    return policy


def valid_policy_scores(policy, features, details):
    scores = policy(features)
    return scores[details['valid_mask']] if 'valid_mask' in details else scores


def observed_features(hidden, logits, embeddings, observed_frames, fps, feature_mode='full'):
    if feature_mode == 'decoder':
        return F.layer_norm(hidden.float(), hidden.shape[-1:]).detach()
    if feature_mode != 'full':
        raise ValueError('Unknown readiness feature mode')
    if hidden.shape[:2] != logits.shape[:2] or observed_frames < 1 or fps <= 0:
        raise ValueError('Invalid observed-prefix features')
    probabilities = logits.float().softmax(-1)
    confidence, candidate = probabilities.max(-1)
    entropy = -(probabilities * probabilities.clamp_min(1e-30).log()).sum(-1) / math.log(logits.shape[-1])
    position = torch.arange(hidden.shape[1], device=hidden.device).expand(hidden.shape[:2]) / 32.
    elapsed = torch.full_like(confidence, observed_frames / fps)
    return torch.cat([F.layer_norm(hidden.float(), hidden.shape[-1:]),
                      F.layer_norm(embeddings(candidate).float(), hidden.shape[-1:]),
                      torch.stack([confidence, entropy, elapsed, position], -1)], -1).detach()


def encoder_policy_features(features, context):
    return dict(decoder=features, memory=context['encoder_outputs'].last_hidden_state.detach(),
                memory_valid=context['attention_mask'].bool().detach())


def add_observed_time(features, observed_frames, fps):
    width = features.shape[-1]
    if width % 2 or not math.isfinite(fps) or fps <= 0 or observed_frames < 1:
        raise ValueError('Time encoding needs an even width, observed frames and positive FPS')
    powers = torch.arange(0, width, 2, device=features.device, dtype=torch.float32) / width
    phase = (observed_frames / fps) / torch.pow(100., powers)
    encoding = torch.empty(width, device=features.device, dtype=torch.float32)
    encoding[0::2], encoding[1::2] = phase.sin(), phase.cos()
    return features + encoding


def action(candidate, eos, readiness, threshold, final, permitted=True, risk=False, deadline=False):
    if candidate == eos:
        return 'EOS' if final else 'READ'
    if final:
        return 'WRITE'
    ready = deadline or (readiness <= threshold if risk else readiness >= threshold)
    return 'WRITE' if permitted and ready else 'READ'


@torch.no_grad()
def training_example(model, raw, text, rng, args, device, feature_mode='full'):
    total = int(raw['src_length_batch'][0])
    endpoints = list(range(getattr(args, 'min_prefix_frames', args.read_stride), total, args.read_stride))
    if not endpoints:
        return None
    end = rng.choice(endpoints)
    prefix = encoder_context(model, raw, end, device)
    reference_history = getattr(args, 'history_mode', 'mixed') == 'reference'
    if getattr(args, 'policy_supervision', 'candidate') in GAIN_METHODS and not reference_history:
        raise ValueError('Reference risk requires reference history')
    generated = not reference_history and rng.random() < .5
    if generated:
        history = []
        for _ in range(rng.randint(1, 12)):
            ids = torch.tensor([[model.mt5_model.config.decoder_start_token_id] + history], device=device)
            _, logits = decode_state(model, prefix, ids)
            candidate = int(logits[0, -1].argmax())
            if candidate == model.mt5_tokenizer.eos_token_id:
                break
            history.append(candidate)
        ids = torch.tensor([[model.mt5_model.config.decoder_start_token_id] + history], device=device)
    else:
        target = model.mt5_tokenizer(text, return_tensors='pt')['input_ids'].to(device)
        ids = model.mt5_model._shift_right(target)
    hidden, prefix_logits = decode_state(model, prefix, ids)
    full = encoder_context(model, raw, total, device)
    _, full_logits = decode_state(model, full, ids)
    supervision = getattr(args, 'policy_supervision', 'candidate')
    if supervision == 'reference_risk':
        labels, candidate, teacher = reference_error_reduction(prefix_logits, full_logits, target)
    elif supervision == 'brier_gain':
        labels, candidate, teacher = reference_brier_gain(prefix_logits, full_logits, target)
    else:
        labels, candidate = policy_supervision(prefix_logits, full_logits,
            supervision, getattr(args, 'competition_topk', 5))
    valid = candidate.ne(model.mt5_tokenizer.eos_token_id)
    details = dict(generated_history=generated, frames=end)
    if reference_history:
        valid &= target.ne(model.mt5_tokenizer.pad_token_id) & target.ne(model.mt5_tokenizer.eos_token_id)
        teacher = full_logits.argmax(-1)
        a, b = candidate.eq(target), teacher.eq(target)
        masks = (~a & b, a & ~b)
        details['case_counts'] = dict(zip(RISK_CASES, [int((m & valid).sum())
            for m in (a & b, masks[0], masks[1], ~a & ~b)]))
        if getattr(args, 'mode', 'train') == 'diagnose':
            details['reversal_examples'] = [dict(position=int(j),
                reference_id=int(target[0,j]), prefix_id=int(candidate[0,j]), full_id=int(teacher[0,j]),
                history=model.mt5_tokenizer.decode(target[0,:j].tolist()),
                reference_token=model.mt5_tokenizer.decode([int(target[0,j])]),
                full_token=model.mt5_tokenizer.decode([int(teacher[0,j])]))
                for j in (masks[1] & valid)[0].nonzero().flatten()[:3]]
    if not valid.any():
        return None
    features = observed_features(hidden, prefix_logits, model.mt5_model.get_input_embeddings(),
                                 end, args.fps, feature_mode)
    if getattr(args, 'time_encoding', False):
        features = add_observed_time(features, end, args.fps)
    if getattr(args, 'policy_arch', 'mlp') == 'cross_attention':
        features = encoder_policy_features(features, prefix)
    details.update(positions=int(valid.sum()), target_mean=float(labels[valid].mean()))
    if getattr(args, 'aux_prefix_brier', False):
        probabilities = prefix_logits[valid].float().softmax(-1)
        reference_probability = probabilities.gather(-1, target[valid].unsqueeze(-1)).squeeze(-1)
        details['prefix_brier'] = 1 - 2*reference_probability + probabilities.square().sum(-1)
    if getattr(args, 'policy_arch', 'mlp') in ('transformer', 'cross_attention'):
        # Keep all causal history positions; invalid loss positions must not compress the text sequence.
        details['valid_mask'] = valid
        return features, labels[valid], details
    return features[valid], labels[valid], details


def next_stream_token(model, policy, context, committed, end, args, device, final, control, risk):
    ids = torch.tensor([[model.mt5_model.config.decoder_start_token_id] + committed], device=device)
    hidden, logits = decode_state(model, context, ids)
    candidate = int(logits[0, -1].argmax())
    if final or control:
        return candidate, None if final else 1.
    features = observed_features(hidden, logits, model.mt5_model.get_input_embeddings(),
                                 end, args.fps, policy.feature_mode)
    if getattr(args, 'time_encoding', False):
        features = add_observed_time(features, end, args.fps)
    if getattr(policy, 'policy_arch', '') == 'cross_attention':
        features = encoder_policy_features(features, context)
    value = policy(features)[0, -1]
    score = float(value if risk else value.sigmoid())
    if not math.isfinite(score):
        raise RuntimeError('Nonfinite policy score')
    return candidate, score


@torch.no_grad()
def beam_mask_draft(model, context, committed, previous_tail, args, device):
    """Search only the uncommitted suffix; old tail supplies a soft probability bias."""
    prefix = [model.mt5_model.config.decoder_start_token_id] + committed
    # generate expands encoder outputs in place for beams; policy still needs batch size one.
    generation_context = dict(context, encoder_outputs=copy.copy(context['encoder_outputs']))
    with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16):
        output = model.mt5_model.generate(
            **generation_context, decoder_input_ids=torch.tensor([prefix], device=device),
            max_new_tokens=args.max_new_tokens-len(committed),
            num_beams=args.mask_beams,
            logits_processor=LogitsProcessorList([
                PreviousOutputBias(previous_tail, args.mask_beta, decoder_prompt_length=len(prefix))]),
        )[0].tolist()
    if output[:len(prefix)] != prefix:
        raise RuntimeError('Beam search changed committed text')
    return output[len(prefix):]


@torch.no_grad()
def stream_with_mask(model, policy, raw, args, device):
    """Keep committed history; discard and regenerate the uncommitted tail each READ."""
    supervision = getattr(args, 'policy_supervision', 'candidate')
    risk = supervision in GAIN_METHODS or supervision in ('reina_logprob_gain_mse', 'brier_gain_corr')
    total = int(raw['src_length_batch'][0])
    eos = model.mt5_tokenizer.eos_token_id
    committed, steps, previous_tail = [], [], []
    eos_frame, truncated = None, False
    for end in chunk_endpoints(total, args.read_stride):
        final = end == total
        context = encoder_context(model, raw, end, device)
        approved, decisions = list(committed), []
        beam = getattr(args, 'mask_beams', 1) > 1
        draft = beam_mask_draft(model, context, committed, previous_tail, args, device) if beam else None
        draft_position = 0
        while True:
            candidate, score = next_stream_token(model, policy, context, approved, end,
                                                args, device, final, False, risk)
            if beam:
                candidate = draft[draft_position]
                draft_position += 1
            chosen = action(candidate, eos, score, args.threshold, final, risk=risk)
            decisions.append(dict(candidate=candidate, action=chosen,
                                  readiness=None if risk else score,
                                  risk_reduction=score if risk else None))
            if chosen == 'EOS':
                eos_frame = end
            if chosen != 'WRITE':
                break
            approved.append(candidate)
            if len(approved) >= args.max_new_tokens:
                truncated = True
                break
        committed = commit_tokens(approved, committed, args.mask_k, final)
        previous_tail = approved[len(committed):]
        steps.append(dict(frames=end, visible_tokens=list(committed),
                          visible=decode_text(model.mt5_tokenizer, committed),
                          approved_tokens=approved, pending_tokens=approved[len(committed):],
                          decisions=decisions, forced=final))
        if final or truncated:
            break
    if steps[-1]['frames'] != total:
        steps.append(dict(frames=total, action='TRUNCATED', forced=True,
                          visible_tokens=list(committed), visible=steps[-1]['visible']))
    return dict(name=raw['name_batch'][0], frames=total, steps=steps,
                prediction=steps[-1]['visible'], eos_frame=eos_frame, truncated=truncated)


@torch.no_grad()
def stream(model, policy, raw, args, device, control=False, *, sweep_cache=None):
    wait_k = getattr(args, 'wait_k', 0)
    mask_k = getattr(args, 'mask_k', 0)
    mask_beams, mask_beta = getattr(args, 'mask_beams', 1), getattr(args, 'mask_beta', 0.)
    if mask_beams < 1 or not 0 <= mask_beta <= 1 or (mask_beta and mask_beams == 1):
        raise ValueError('Biased mask decoding requires beam search and beta in [0,1]')
    if mask_beams > 1 and (wait_k or control or getattr(policy, 'feature_mode', None) != 'decoder'):
        raise ValueError('Beam mask decoding requires decoder-only policy without wait-k/control')
    if mask_k < 0 or (mask_k and (wait_k or control)):
        raise ValueError('Mask-k must be nonnegative and is evaluated separately from wait-k/control')
    if mask_k or mask_beams > 1:
        return stream_with_mask(model, policy, raw, args, device)
    if wait_k < 0 or (wait_k and control):
        raise ValueError('Hybrid wait-k must be nonnegative and cannot combine with wait1 control')
    supervision = getattr(args, 'policy_supervision', 'candidate')
    risk = not control and (supervision in GAIN_METHODS or supervision in ('reina_logprob_gain_mse', 'brier_gain_corr'))
    total = int(raw['src_length_batch'][0])
    eos = model.mt5_tokenizer.eos_token_id
    committed, steps = [], []
    eos_frame, truncated = None, False
    for chunk, end in enumerate(chunk_endpoints(total, args.read_stride), 1):
        final = end == total
        budget = args.max_new_tokens if final else write_budget(chunk, len(committed), 1)
        if control and not budget:
            continue
        if sweep_cache is None:
            context = encoder_context(model, raw, end, device)
        else:
            contexts, candidates = sweep_cache
            if end not in contexts:
                contexts[end] = encoder_context(model, raw, end, device)
            context = contexts[end]
        emitted = 0
        while True:
            if sweep_cache is None:
                candidate, score = next_stream_token(model, policy, context, committed, end,
                                                    args, device, final, control, risk)
            else:
                key = end, tuple(committed)
                if key not in candidates:
                    candidates[key] = next_stream_token(model, policy, context, committed, end,
                                                        args, device, final, control, risk)
                candidate, score = candidates[key]
            deadline = wait_k > 0 and write_budget(chunk, len(committed), wait_k) > 0
            chosen = action(candidate, eos, score, args.threshold, final,
                            permitted=not control or emitted < budget, risk=risk, deadline=deadline)
            if chosen == 'WRITE':
                committed.append(candidate)
                emitted += 1
                truncated = len(committed) >= args.max_new_tokens
            elif chosen == 'EOS':
                eos_frame = end
            steps.append(dict(frames=end, action=chosen, candidate=candidate,
                              readiness=None if control or risk else score,
                              risk_reduction=score if risk else None, forced=final,
                              visible_tokens=list(committed), visible=decode_text(model.mt5_tokenizer, committed)))
            if wait_k:
                steps[-1]['waitk_deadline'] = deadline
            if chosen != 'WRITE' or truncated:
                break
            if control and not final and emitted == budget:
                break
        if eos_frame is not None or truncated:
            break
    if steps[-1]['frames'] != total:
        steps.append(dict(frames=total, action='TRUNCATED', visible_tokens=list(committed), visible=steps[-1]['visible']))
    return dict(name=raw['name_batch'][0], frames=total, steps=steps, prediction=steps[-1]['visible'],
                eos_frame=eos_frame, truncated=truncated)


def stream_thresholds(model, policy, raw, args, device, thresholds):
    """One video and eval-mode policy; share observations across thresholds only."""
    if model.training or policy.training:
        raise ValueError('Threshold sweep requires eval-mode models')
    sweep_args = copy.copy(args)
    cache = ({}, {})
    records = {}
    for threshold in thresholds:
        sweep_args.threshold = threshold
        records[threshold] = stream(model, policy, raw, sweep_args, device, sweep_cache=cache)
    return records


def evaluation_summary(records, args, policy, split, control):
    stats = summarize(records, args)
    stats.update(method=policy.method if policy is not None else METHOD,
                 policy_supervision=getattr(args, 'policy_supervision', 'candidate'),
                 threshold=None if control else args.threshold, control_wait1=control,
                 read_stride=args.read_stride, fps=args.fps, mask_k=getattr(args, 'mask_k', 0),
                 eval_split=split, eos_rule='Nonfinal EOS reads; final EOS terminates')
    if getattr(args, 'wait_k', 0):
        stats['wait_k'] = args.wait_k
    return stats


@torch.no_grad()
def evaluate(model, policy, args, device, output, limit=0, control=False):
    output.mkdir(parents=True, exist_ok=False)
    split = getattr(args, 'eval_split', 'test')
    data, _ = loader(args, split, limit)
    records = []
    if policy is not None:
        policy.eval()
    with (output / 'samples.jsonl').open('x') as handle:
        for index, (raw, target) in enumerate(data):
            record = score_record(stream(model, policy, raw, args, device, control), target['gt_sentence'][0])
            records.append(record)
            handle.write(json.dumps(record, ensure_ascii=False) + '\n')
            handle.flush()
            if index % 20 == 0 or index + 1 == len(data):
                print(f'{output.name} [{index + 1}/{len(data)}] {record["prediction"]}', flush=True)
    stats = evaluation_summary(records, args, policy, split, control)
    (output / 'summary.json').write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats), flush=True)
    return stats


def evaluate_thresholds(model, policy, args, device, outputs, limit=0):
    """Evaluate the same videos and checkpoints at every threshold in one pass."""
    split = getattr(args, 'eval_split', 'test')
    data, _ = loader(args, split, limit)
    policy.eval()
    with ExitStack() as stack:
        files = {}
        for threshold, output in outputs.items():
            output.mkdir(parents=True, exist_ok=False)
            files[threshold] = stack.enter_context((output/'samples.jsonl').open('x'))
        for index, (raw, target) in enumerate(data):
            results = stream_thresholds(model, policy, raw, args, device, outputs)
            for threshold, record in results.items():
                record = score_record(record, target['gt_sentence'][0])
                files[threshold].write(json.dumps(record, ensure_ascii=False)+'\n')
            if index % 20 == 0 or index + 1 == len(data):
                for handle in files.values():
                    handle.flush()
                print(f'cached sweep {len(outputs)} thresholds [{index+1}/{len(data)}]', flush=True)

    sweep_args = copy.copy(args)
    summaries = {}
    for threshold, output in outputs.items():
        with (output/'samples.jsonl').open() as handle:
            records = [json.loads(line) for line in handle]
        sweep_args.threshold = threshold
        stats = evaluation_summary(records, sweep_args, policy, split, False)
        (output/'summary.json').write_text(json.dumps(stats, indent=2))
        summaries[threshold] = stats
        print(json.dumps(stats), flush=True)
    return summaries


def save_policy(path, policy, args, base_hash, epoch, stats):
    state = dict(method=policy.method, feature_mode=policy.feature_mode,
                 policy=policy.state_dict(), args=vars(args), base_sha256=base_hash,
                 epoch=epoch, stats=stats)
    temporary = path.with_suffix('.tmp')
    torch.save(state, temporary)
    temporary.replace(path)


def verify(model, policy, data, args, device, output):
    # EOS-only prefixes are valid skipped examples, not a failed gradient check.
    for raw, target in data:
        example = training_example(model, raw, target['gt_sentence'][0], random.Random(42),
                                   args, device, policy.feature_mode)
        if example is not None:
            break
    else:
        raise ValueError('Verification found no non-EOS training positions')
    total = int(raw['src_length_batch'][0]); end = min(args.read_stride, total - 1)
    if end < 1:
        raise ValueError('Verification requires a nontrivial raw pose sample')
    changed = copy.deepcopy(raw)
    changed['raw_keypoints'][end:] += 1000
    changed['raw_scores'][end:] *= 0
    a = encoder_context(model, raw, end, device)['encoder_outputs'].last_hidden_state
    b = encoder_context(model, changed, end, device)['encoder_outputs'].last_hidden_state
    assert torch.equal(a, b), 'Observed-prefix features leaked future raw pose'
    features, labels, details = example
    expected_width = model.mt5_model.config.d_model if policy.feature_mode == 'decoder' else 2*model.mt5_model.config.d_model+4
    assert (features['decoder'] if isinstance(features, dict) else features).shape[-1] == expected_width
    policy_loss(valid_policy_scores(policy, features, details), labels, args).backward()
    assert any(p.grad is not None and bool(p.grad.abs().sum() > 0) for p in policy.parameters())
    assert all(p.grad is None and not p.requires_grad for p in model.parameters())
    policy.zero_grad(set_to_none=True)
    policy.eval()
    with torch.no_grad():
        before = policy(features)
        width = model.mt5_model.config.d_model
        clone = (CrossAttentionReadinessGate(width) if isinstance(policy, CrossAttentionReadinessGate)
                 else TransformerReadinessGate(width) if isinstance(policy, TransformerReadinessGate)
                 else ReadinessGate(width, policy.feature_mode)).to(device).eval()
        clone.load_state_dict(policy.state_dict(), strict=True)
        assert torch.equal(before, clone(features))
    (output / 'verification.json').write_text(json.dumps(dict(
        raw_prefix_invariance=True, translator_frozen_no_grad=True, policy_gradient=True,
        policy_state_roundtrip=True, features_have_no_teacher_or_total_duration=True), indent=2))


def main(args, epoch_callback=None):
    if getattr(args, 'mask_k', 0) < 0 or (getattr(args, 'mask_k', 0) and
                                       (getattr(args, 'wait_k', 0) or args.control_wait1)):
        raise ValueError('Mask-k must be nonnegative and is evaluated separately from wait-k/control')
    if getattr(args, 'wait_k', 0) < 0 or (getattr(args, 'wait_k', 0) and args.control_wait1):
        raise ValueError('Hybrid wait-k must be nonnegative and cannot combine with wait1 control')
    checkpoint = None
    if args.policy_checkpoint and args.mode == 'eval':
        checkpoint = torch.load(args.policy_checkpoint, map_location='cpu')
        args.policy_supervision = checkpoint['args'].get('policy_supervision', 'candidate')
        args.history_mode = checkpoint['args'].get('history_mode', 'mixed')
        args.time_encoding = checkpoint['args'].get('time_encoding', False)
        args.policy_arch = checkpoint['args'].get('policy_arch', 'mlp')
    if getattr(args, 'time_encoding', False) and (args.policy_supervision != 'brier_gain' or args.policy_features != 'decoder'):
        raise ValueError('Time-encoding experiment requires decoder-only Brier gain')
    if getattr(args, 'policy_arch', 'mlp') in ('transformer', 'cross_attention') and (args.policy_supervision != 'brier_gain' or args.policy_features != 'decoder'):
        raise ValueError('Attention experiment requires decoder-only Brier gain')
    risk = args.policy_supervision in GAIN_METHODS
    if risk and (args.history_mode != 'reference' or args.policy_features != 'decoder' or args.hard_example_alpha):
        raise ValueError('Reference risk requires reference history, decoder-only, unweighted MSE')
    if args.mode == 'diagnose' and not risk:
        raise ValueError('Diagnosis requires reference_risk or brier_gain supervision')
    threshold_bound = 2 if args.policy_supervision == 'brier_gain' else 1
    if not math.isfinite(args.hard_example_alpha) or args.hard_example_alpha < 0:
        raise ValueError('hard_example_alpha must be finite and nonnegative')
    if args.competition_topk < 2:
        raise ValueError('competition_topk must be at least 2')
    if (args.fps != READINESS_FPS.get(args.dataset) or args.rgb_support or args.future_mask_count or args.distill_weight
            or args.max_length != 100000 or args.read_stride != 10
            or args.epochs < 1 or not (-threshold_bound if risk else 0) <= args.threshold <= threshold_bound or args.lr <= 0
            or args.max_new_tokens < 1 or args.train_limit < 0 or args.test_limit < 0 or args.diagnostic_limit < 1
            or args.min_prefix_frames < args.read_stride or args.min_prefix_frames % args.read_stride):
        raise ValueError('Requires full-frame pose-only READ10 and valid readiness settings')
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    utils.set_seed(args.seed)
    device = torch.device('cuda', 0)
    model = Uni_Sign(args).to(device).eval().requires_grad_(False)
    base_hash = fingerprint(args.finetune)
    state = torch.load(args.finetune, map_location='cpu')
    load_unisign_checkpoint(model, state['model'], initialize_future_mask=True)
    del state
    policy = make_policy(model.mt5_model.config.d_model, args).to(device)
    if args.policy_checkpoint:
        state = checkpoint if checkpoint is not None else torch.load(args.policy_checkpoint, map_location='cpu')
        if state['method'] != policy.method or state['base_sha256'] != base_hash:
            raise ValueError('Policy/translator checkpoint mismatch')
        policy.load_state_dict(state['policy'], strict=True)
        if args.mode == 'eval':
            args.policy_supervision = state['args'].get('policy_supervision', 'candidate')
    (output / 'args.json').write_text(json.dumps(vars(args), indent=2))
    (output / 'translator.json').write_text(json.dumps(dict(checkpoint=args.finetune,
        sha256=base_hash, frozen=True, feature_mode=policy.feature_mode,
        trainable_policy_parameters=sum(p.numel() for p in policy.parameters())), indent=2))
    if args.mode == 'eval':
        if not args.control_wait1 and not args.policy_checkpoint:
            raise ValueError('Evaluation needs a trained policy or explicit wait1 control')
        evaluate(model, policy, args, device, output / args.eval_split, args.test_limit, args.control_wait1)
        return
    data, _ = loader(args, 'dev' if args.mode == 'diagnose' else 'train',
                     args.diagnostic_limit if args.mode == 'diagnose' else args.train_limit)
    if args.mode == 'diagnose':
        counts = dict.fromkeys(RISK_CASES, 0)
        skipped = 0
        predictions, targets = [], []
        policy.eval()
        with (output / 'examples.jsonl').open('x') as handle:
            for index, (raw, target) in enumerate(data):
                example = training_example(model, raw, target['gt_sentence'][0],
                    random.Random(args.seed + 1000003 + index), args, device, policy.feature_mode)
                if example is None:
                    skipped += 1
                    continue
                details = example[2]
                targets.extend(example[1].tolist())
                if args.policy_checkpoint:
                    with torch.no_grad():
                        predictions.extend(valid_policy_scores(policy, example[0], example[2]).tolist())
                for key in counts:
                    counts[key] += details['case_counts'][key]
                record_details = {k: v for k, v in details.items() if k != 'valid_mask'}
                handle.write(json.dumps(dict(name=raw['name_batch'][0], **record_details), ensure_ascii=False)+'\n')
                handle.flush()
                if index % 20 == 0:
                    print(json.dumps(dict(video=index+1, counts=counts)), flush=True)
        positions = sum(counts.values())
        if not positions:
            raise RuntimeError('No diagnostic positions')
        report = dict(videos=len(data), skipped=skipped, positions=positions, counts=counts,
            fractions={k:v/positions for k,v in counts.items()},
            population='First diagnostic-limit dev videos; one seed42 prefix each; reference history; '
                       'excludes reference padding/EOS and prefix EOS candidates')
        gains = torch.tensor(targets)
        report['gain'] = dict(mean=float(gains.mean()), std=float(gains.std(unbiased=False)),
            minimum=float(gains.min()), maximum=float(gains.max()), negative_fraction=float((gains<0).float().mean()))
        (output / 'diagnosis.json').write_text(json.dumps(report, indent=2))
        if args.policy_checkpoint:
            (output / 'calibration.json').write_text(json.dumps(risk_calibration(predictions, targets), indent=2))
        print(json.dumps(report), flush=True)
        return
    if args.verify:
        verify(model, policy, data, args, device, output)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=1e-4)
    for epoch in range(1, args.epochs + 1):
        policy.train()
        totals = dict(loss_sum=0., positions=0, examples=0, skipped=0, generated_examples=0, target_sum=0.,
                      bce_sum=0., absolute_error_sum=0., single_position_examples=0)
        if args.history_mode == 'reference':
            totals['case_counts'] = dict.fromkeys(RISK_CASES, 0)
        for index, (raw, target) in enumerate(data):
            rng = random.Random(args.seed + epoch * 1000003 + index)
            example = training_example(model, raw, target['gt_sentence'][0], rng, args, device,
                                       policy.feature_mode)
            if example is None:
                totals['skipped'] += 1
                continue
            features, labels, details = example
            optimizer.zero_grad(set_to_none=True)
            scores = valid_policy_scores(policy, features, details)
            loss = policy_loss(scores, labels, args)
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite readiness loss')
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            assert all(p.grad is None for p in model.parameters())
            totals['loss_sum'] += float(loss) * len(labels)
            if not risk:
                totals['bce_sum'] += float(F.binary_cross_entropy_with_logits(scores.detach(), labels)) * len(labels)
            predictions = scores.detach() if risk else scores.detach().sigmoid()
            totals['absolute_error_sum'] += float((predictions - labels).abs().sum())
            for key, count in details.get('case_counts', {}).items():
                totals['case_counts'][key] += count
            totals['single_position_examples'] += int(len(labels) == 1)
            totals['target_sum'] += float(labels.sum())
            totals['positions'] += len(labels)
            totals['examples'] += 1
            totals['generated_examples'] += int(details['generated_history'])
            if index % 100 == 0:
                print(f'epoch={epoch} video={index+1}/{len(data)} loss={float(loss):.5f} '
                      f'target={float(labels.mean()):.3f} positions={len(labels)}', flush=True)
        if not totals['positions']:
            raise RuntimeError('No controllable training positions')
        totals.update(epoch=epoch, loss=totals['loss_sum'] / totals['positions'],
                      unweighted_bce=None if risk else totals['bce_sum'] / totals['positions'],
                      mean_absolute_error=totals['absolute_error_sum'] / totals['positions'],
                      target_mean=totals['target_sum'] / totals['positions'])
        policy.eval()
        save_policy(output / f'epoch{epoch}_policy.pth', policy, args, base_hash, epoch, totals)
        save_policy(output / 'last_policy.pth', policy, args, base_hash, epoch, totals)
        with (output / 'train.jsonl').open('a') as handle:
            handle.write(json.dumps(totals) + '\n')
        if args.probe_limit:
            evaluate(model, policy, args, device, output / f'probe_epoch{epoch}', args.probe_limit)
        print(json.dumps(totals), flush=True)
        if epoch_callback is not None:
            epoch_callback(model, policy, args, device, epoch)
    assert fingerprint(args.finetune) == base_hash
    print('READINESS_TRAIN_COMPLETE', flush=True)


def get_parser():
    parser = argparse.ArgumentParser(parents=[utils.get_args_parser()])
    parser.set_defaults(dataset='CSL_Daily', task='SLT', max_length=100000, batch_size=1,
                        future_aware=True, future_mask_count=0, epochs=3, lr=1e-4)
    parser.add_argument('--mode', choices=['train', 'eval', 'diagnose'], default='train')
    parser.add_argument('--read-stride', type=int, default=10)
    parser.add_argument('--threshold', type=float, default=.85)
    parser.add_argument('--fps', type=float, default=30.)
    parser.add_argument('--max-new-tokens', type=int, default=100)
    parser.add_argument('--train-limit', type=int, default=0)
    parser.add_argument('--test-limit', type=int, default=0)
    parser.add_argument('--eval-split', choices=['dev', 'test'], default='test')
    parser.add_argument('--diagnostic-limit', type=int, default=256)
    parser.add_argument('--probe-limit', type=int, default=128)
    parser.add_argument('--policy-checkpoint', default='')
    parser.add_argument('--policy-features', choices=['full', 'decoder'], default='full')
    parser.add_argument('--min-prefix-frames', type=int, default=10)
    parser.add_argument('--hard-example-alpha', type=float, default=0.)
    parser.add_argument('--policy-supervision', choices=['candidate', 'distribution', 'competition', 'candidate_js', 'support_js', 'reference_risk', 'brier_gain'], default='candidate')
    parser.add_argument('--history-mode', choices=['mixed', 'reference'], default='mixed')
    parser.add_argument('--competition-topk', type=int, default=5)
    parser.add_argument('--control-wait1', action='store_true')
    parser.add_argument('--wait-k', type=int, default=0,
                        help='WRITE if policy agrees OR wait-k deadline is due; 0 disables the deadline')
    parser.add_argument('--mask-k', type=int, default=0,
                        help='Withhold k candidate tail tokens; regenerate them on the next visual prefix')
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--time-encoding', action='store_true')
    parser.add_argument('--policy-arch', choices=['mlp', 'transformer', 'cross_attention'], default='mlp')
    return parser


if __name__ == '__main__':
    main(get_parser().parse_args())
