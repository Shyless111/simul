"""Brier V2: standardized signed gains, sigmoid MLP/causal Transformer, correlation loss."""
import argparse
import copy
import csv
import json
import math
import os
import random
import shutil
import subprocess

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

import utils
from adaptive_read_write import encoder_context, fingerprint, loader
from future_context import load_unisign_checkpoint
from grpo_read_write import summarize
from models import Uni_Sign
from regret_readiness import (ReadinessGate, TransformerReadinessGate, CrossAttentionReadinessGate,
                             evaluate, evaluate_thresholds, save_policy, training_example)
from script.audit_candidate_readiness import read_records, validate_record
from script.readiness_curve_selection import select_curve
from script.run_readiness_offline5 import REFERENCE, wait_gpu
from script.run_readiness_p2f import PROJECT


METHOD = 'BrierGain-BatchNorm-Sigmoid-Correlation-v2'
TRANSFORMER_METHOD = 'BrierGain-BatchNorm-Sigmoid-Correlation-Transformer2x512-v2'
CROSS_METHOD = 'BrierGain-BatchNorm-Sigmoid-Correlation-CrossAttention-v2'
ALPHAS = [0., .05, .1, .2, .3, .4, .45, .5, .55, .6, .75, 1.]
BASE = PROJECT/'out/csl_daily_stable_offline20_min20_4gpu_20261118/base/best_checkpoint.pth'


def output_root(args):
    suffix = {'mlp': '', 'transformer': '_transformer', 'cross_attention': '_cross_attention'}[args.policy_arch]
    default = 'out/csl_daily_brier_policy_v2_20261121'+suffix+('_smoke' if args.smoke else '')
    return PROJECT/(args.output_dir or default)


class BrierCorrelationPolicy(ReadinessGate):
    def __init__(self, width):
        super().__init__(width, 'decoder')
        self.method = METHOD

    def forward(self, features):
        # LayerNorm is already applied by V1 observed_features, identically at train and inference.
        return super().forward(features).sigmoid()


class BrierTransformerCorrelationPolicy(TransformerReadinessGate):
    method = TRANSFORMER_METHOD

    def forward(self, features):
        return super().forward(features).sigmoid()


class BrierCrossAttentionCorrelationPolicy(CrossAttentionReadinessGate):
    method = CROSS_METHOD

    def forward(self, features, valid=None):
        return super().forward(features, valid).sigmoid()


def prepare_example(item):
    features, labels, details = item
    if 'valid_mask' in details:
        # Preserve every history position; only the loss/normalization excludes invalid targets.
        valid = details['valid_mask'][0]
        gains = labels.new_zeros(valid.shape)
        gains[valid] = labels
        if isinstance(features, dict):
            return (features['decoder'][0].cpu(), gains.cpu(), valid.cpu(),
                    features['memory'][0].cpu(), features['memory_valid'][0].cpu())
        return features[0].cpu(), gains.cpu(), valid.cpu()
    return features.cpu(), labels.cpu()


def correlation_loss(q, gains, valid, lambda_reg=.05, epsilon=1e-5):
    if (q.shape != gains.shape or valid.shape != gains.shape or valid.dtype != torch.bool
            or not valid.any() or not math.isfinite(epsilon) or epsilon <= 0
            or not math.isfinite(lambda_reg) or lambda_reg < 0):
        raise ValueError('Need matching nonempty valid positions, positive epsilon, nonnegative regularization')
    probabilities, values = q[valid].float(), gains.detach()[valid].float()
    if (not torch.isfinite(probabilities).all() or not torch.isfinite(values).all()
            or (probabilities < 0).any() or (probabilities > 1).any()):
        raise ValueError('Expected finite gains and sigmoid probabilities')
    mean, variance = values.mean(), values.var(unbiased=False)
    # Epsilon handles small variance; one token or constant gains give exactly zero correlation.
    z = (values - mean) / (variance + epsilon).sqrt()
    corr, reg = -(probabilities * z).mean(), probabilities.square().mean()
    loss = corr + lambda_reg * reg
    stats = dict(corr_loss=float(corr.detach()), reg_loss=float(reg.detach()),
        total_loss=float(loss.detach()), q_mean=float(probabilities.detach().mean()),
        q_std=float(probabilities.detach().std(unbiased=False)), gain_mean=float(mean),
        gain_std=float(variance.sqrt()), valid_tokens=values.numel(),
        low_variance_batch=bool(variance <= epsilon))
    return loss, stats


def batch_loss(policy, examples, args, device):
    if isinstance(policy, BrierCrossAttentionCorrelationPolicy):
        hidden,gains,valid,memory,memory_valid=[pad_sequence(list(values),batch_first=True).to(device)
                                              for values in zip(*examples)]
        lengths=torch.tensor([len(e[0]) for e in examples],device=device)
        history_valid=torch.arange(hidden.shape[1],device=device)[None,:]<lengths[:,None]
        features=dict(decoder=hidden,memory=memory,memory_valid=memory_valid)
        return correlation_loss(policy(features,history_valid),gains,valid,args.lambda_reg,args.bn_epsilon)
    if isinstance(policy, BrierTransformerCorrelationPolicy):
        features, gains, valid = [pad_sequence(list(values), batch_first=True).to(device)
                                  for values in zip(*examples)]
        return correlation_loss(policy(features), gains, valid, args.lambda_reg, args.bn_epsilon)
    features = torch.cat([x for x, _ in examples]).to(device)
    gains = torch.cat([y for _, y in examples]).to(device)
    # V1 has already removed PAD, reference EOS and prefix-candidate EOS positions.
    valid = torch.ones_like(gains, dtype=torch.bool)
    return correlation_loss(policy(features), gains, valid, args.lambda_reg, args.bn_epsilon)


def verify(model, policy, data, args, device, output):
    examples = []
    for raw, target in data:
        item = training_example(model, raw, target['gt_sentence'][0], random.Random(42), args, device, 'decoder')
        if item is not None:
            examples.append(prepare_example(item))
        if len(examples) == 2:
            break
    if not examples:
        raise ValueError('No valid Brier training positions')
    assert all(not value.requires_grad for item in examples for value in item)
    end = min(10, int(raw['src_length_batch'][0])-1)
    changed = copy.deepcopy(raw)
    changed['raw_keypoints'][end:] += 1000
    changed['raw_scores'][end:] *= 0
    assert torch.equal(encoder_context(model, raw, end, device)['encoder_outputs'].last_hidden_state,
                       encoder_context(model, changed, end, device)['encoder_outputs'].last_hidden_state)
    loss, _ = batch_loss(policy, examples, args, device)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in policy.parameters())
    assert any(p.grad.abs().sum() > 0 for p in policy.parameters())
    assert all(p.grad is None and not p.requires_grad for p in model.parameters())
    policy.zero_grad(set_to_none=True)
    policy.eval()
    clone = type(policy)(model.mt5_model.config.d_model).to(device).eval()
    clone.load_state_dict(policy.state_dict(), strict=True)
    with torch.no_grad():
        features = examples[0][0].to(device)
        if isinstance(policy, BrierCrossAttentionCorrelationPolicy):
            features=dict(decoder=features.unsqueeze(0),memory=examples[0][3].unsqueeze(0).to(device),
                          memory_valid=examples[0][4].unsqueeze(0).to(device))
            short=dict(features,decoder=features['decoder'][:,:1])
            assert torch.allclose(policy(features)[:,:1],policy(short),atol=2e-5,rtol=1e-5)
        elif isinstance(policy, BrierTransformerCorrelationPolicy):
            features = features.unsqueeze(0)
            assert torch.allclose(policy(features)[:,:1], policy(features[:,:1]), atol=2e-5, rtol=1e-5)
        q = policy(features)
        assert torch.equal(q, clone(features)) and ((q > 0) & (q < 1)).all()
    (output/'verification.json').write_text(json.dumps(dict(raw_prefix_invariance=True,
        translator_frozen=True, policy_gradient=True, gain_detached=True,
        state_roundtrip=True, sigmoid_output=True), indent=2))


def evaluate_epoch(model, policy, args, device, root, epoch, rows, writer, handle):
    policy.eval()
    eval_args = copy.copy(args)
    eval_args.policy_supervision = 'brier_gain_corr'
    expected = 2 if args.smoke else 1176
    eval_args.eval_split = 'test'
    references = read_records(REFERENCE)
    cached = None
    if getattr(args, 'cached_threshold_sweep', False) and len(args.alphas) > 1:
        outputs = {alpha: root/f'test_epoch{epoch}_alpha{alpha}' for alpha in args.alphas}
        cached = evaluate_thresholds(model, policy, eval_args, device, outputs, 2 if args.smoke else 0)
    for alpha in args.alphas:
        eval_args.threshold = alpha
        output = root/f'test_epoch{epoch}_alpha{alpha}'
        stats = (cached[alpha] if cached is not None else
                 evaluate(model, policy, eval_args, device, output, 2 if args.smoke else 0))
        records = read_records(output/'samples.jsonl')
        assert len(records) == len({r['name'] for r in records}) == expected
        for record, reference in zip(records, references):
            validate_record(record, reference)
            eos = record['steps'][-1]['candidate']
            for step in record['steps']:
                if not step['forced']:
                    q = step['risk_reduction']
                    assert 0 <= q <= 1
                    if step['candidate'] != eos:
                        assert (step['action'] == 'READ') == (q > alpha)
        assert stats['method'] == policy.method and stats['eval_split'] == 'test'
        assert stats['ne'] == stats['early_eos_samples'] == stats['truncated_samples'] == 0
        for key, value in summarize(records, args).items():
            assert math.isfinite(value) and math.isclose(value, stats[key], abs_tol=1e-9, rel_tol=0)
        row = dict(epoch=epoch, split='test', alpha=alpha, samples=expected,
            bleu4=stats['bleu4'], token_al_ms=stats['al_ms'], character_al_ms=stats['character_al_ms'], ne=stats['ne'])
        rows.append(row); writer.writerow(row); handle.flush()
    (root/f'epoch{epoch}_evaluation_COMPLETE').touch()


def main(args):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(args.gpu):
        raise ValueError('Set CUDA_VISIBLE_DEVICES to the selected physical --gpu')
    if (args.policy_batch_size < 1 or args.epochs < 1 or args.lr <= 0
            or not math.isfinite(args.lambda_reg) or args.lambda_reg < 0
            or not math.isfinite(args.bn_epsilon) or args.bn_epsilon <= 0
            or args.dataset != 'CSL_Daily' or args.rgb_support or args.max_length != 100000
            or args.future_mask_count or args.distill_weight):
        raise ValueError('Invalid Brier V2 configuration; requires frozen full-frame pose-only base')
    args.read_stride, args.min_prefix_frames, args.fps, args.max_new_tokens = 10, 20, 30., 100
    args.history_mode, args.policy_supervision = 'reference', 'brier_gain'
    args.inference_supervision = 'brier_gain_corr'
    args.alphas = [.25, .75] if args.smoke else ALPHAS
    if args.smoke:
        args.epochs, args.policy_batch_size = 2, 4
    transformer = args.policy_arch == 'transformer'
    cross = args.policy_arch == 'cross_attention'
    method = TRANSFORMER_METHOD if transformer else METHOD
    if cross:
        method=CROSS_METHOD
    root = output_root(args)
    root.mkdir(parents=True, exist_ok=False)
    policy_dir = root/'policy'; policy_dir.mkdir()
    base_hash = fingerprint(args.finetune)
    protocol = dict(vars(args), method=method, base_sha256=base_hash,
        architecture='LayerNorm -> 768-to-512 -> 2 causal Transformer layers, 4 heads, FF2048, dropout0.1 -> scalar -> sigmoid' if transformer else 'LayerNorm -> 768-to-128 GELU -> scalar -> sigmoid',
        sequence_handling='Full right-shifted text history; causal attention; right padding; loss-only valid mask' if transformer else 'Independent valid token features',
        loss='-mean(q*z) + lambda_reg*mean(q^2)',
        gain='B(prefix,GT)-B(full,GT), signed, all vocabulary; same reference history',
        normalization='train batch valid tokens only, population variance, epsilon, no running statistics',
        exclusions='V1 unchanged: PAD/reference EOS/prefix candidate EOS',
        zero_variance='z=0 for singleton/constant batch; regularization remains; empty examples skipped',
        inference='q>alpha READ else WRITE; READ10; greedy append-only; nonfinal EOS READ; final bypass',
        schedule='each epoch: train, save, full test alpha grid, then next epoch; no dev evaluation',
        selection='test curves per explicit user request; not independent final test',
        limitations=[f'batch{args.policy_batch_size} vs V1 single-video updates changes optimization budget',
                     'existing base was test-selected; not independent end-to-end test',
                     'reference-history training / generated-history inference',
                     'correlation objective, not calibrated gain regression or correctness probability'])
    if cross:
        protocol.update(architecture='LayerNorm decoder -> 1 Transformer Decoder layer, width768, heads4, FF3072, dropout0.1 -> Linear768-768 -> Tanh -> Linear768-1 -> sigmoid',
            sequence_handling='Full right-shifted history; causal target attention; target padding masked; original noncontiguous valid-label mask only for loss and normalization',
            memory='Detached current-prefix mT5 Encoder output, valid prompt and visual positions; source padding masked; full-video memory never passed to policy',
            architecture_controls=['out/csl_daily_brier_policy_v2_20261121','out/csl_daily_brier_policy_v2_20261121_transformer'])
    (root/'protocol.json').write_text(json.dumps(protocol, indent=2))
    subprocess.run(['tar', '-czf', str(root/'source.tar.gz'), 'brier_policy_v2.py', 'regret_readiness.py','reina_policy.py',
        'models.py', 'datasets.py', 'utils.py', 'adaptive_read_write.py', 'divergence_policy.py',
        'future_context.py', 'streaming_eval.py', 'streaming_metrics.py', 'grpo_read_write.py',
        'tests/test_brier_policy_v2.py','tests/test_cross_attention_variants.py'], cwd=PROJECT, check=True)
    try:
        wait_gpu(args.gpu)
        utils.set_seed(args.seed)
        device = torch.device('cuda', 0)
        model = Uni_Sign(args).to(device).eval().requires_grad_(False)
        state = torch.load(args.finetune, map_location='cpu')
        load_unisign_checkpoint(model, state['model'], initialize_future_mask=True)
        del state
        policy_class = BrierCrossAttentionCorrelationPolicy if cross else BrierTransformerCorrelationPolicy if transformer else BrierCorrelationPolicy
        policy = policy_class(model.mt5_model.config.d_model).to(device)
        data, _ = loader(args, 'train', 8 if args.smoke else 0)
        verify(model, policy, data, args, device, policy_dir)
        optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=1e-4)
        rows = []
        with (root/'results.csv').open('x') as handle:
            writer = csv.DictWriter(handle, fieldnames=['epoch','split','alpha','samples','bleu4',
                'token_al_ms','character_al_ms','ne'])
            writer.writeheader(); handle.flush()
            for epoch in range(1, args.epochs+1):
                print(f'TRAIN_EPOCH_START {epoch}', flush=True)
                policy.train()
                pending, positions, examples, skipped, updates = [], 0, 0, 0, 0
                totals = {}
                for index, (raw, target) in enumerate(data):
                    item = training_example(model, raw, target['gt_sentence'][0],
                        random.Random(args.seed+epoch*1000003+index), args, device, 'decoder')
                    if item is None:
                        skipped += 1
                    else:
                        pending.append(prepare_example(item)); examples += 1
                    if pending and (len(pending) == args.policy_batch_size or index+1 == len(data)):
                        optimizer.zero_grad(set_to_none=True)
                        loss, details = batch_loss(policy, pending, args, device)
                        if not torch.isfinite(loss):
                            raise RuntimeError('Nonfinite Brier V2 loss')
                        loss.backward()
                        nn.utils.clip_grad_norm_(policy.parameters(), 1., error_if_nonfinite=True)
                        optimizer.step()
                        assert all(p.grad is None for p in model.parameters())
                        n = details['valid_tokens']; positions += n; updates += 1
                        for key, value in details.items():
                            if key in ('valid_tokens', 'low_variance_batch'):
                                continue
                            totals[key] = totals.get(key, 0.) + value*n
                        with (root/'updates.jsonl').open('a') as progress:
                            progress.write(json.dumps(dict(epoch=epoch,video=index+1,update=updates,**details))+'\n')
                        if updates % 10 == 0 or index+1 == len(data):
                            print(json.dumps(dict(epoch=epoch,video=index+1,total=len(data),**details)), flush=True)
                        pending = []
                assert positions and examples+skipped == len(data)
                stats = dict(epoch=epoch,examples=examples,skipped=skipped,positions=positions,updates=updates,
                    **{k: v/positions for k,v in totals.items()})
                stats['aggregation'] = 'valid-token-weighted batch statistics; q_std/gain_std are within-batch'
                save_policy(policy_dir/f'epoch{epoch}_policy.pth', policy, args, base_hash, epoch, stats)
                save_policy(policy_dir/'last_policy.pth', policy, args, base_hash, epoch, stats)
                with (policy_dir/'train.jsonl').open('a') as progress:
                    progress.write(json.dumps(stats)+'\n')
                print(f'EVALUATE_EPOCH_START {epoch}', flush=True)
                evaluate_epoch(model, policy, args, device, root, epoch, rows, writer, handle)
                print(f'EVALUATE_EPOCH_COMPLETE {epoch}', flush=True)
        curves = {e:[r for r in rows if r['epoch']==e] for e in range(1,args.epochs+1)}
        if not args.smoke:
            selection = select_curve(curves, curves[1])
            selection.update(selection_split='test', test_used_for_policy_selection=True)
            (root/'selection.json').write_text(json.dumps(selection, indent=2))
            shutil.copy2(policy_dir/f'epoch{selection["best_epoch"]}_policy.pth', policy_dir/'best_policy.pth')
        assert len(rows) == args.epochs*len(args.alphas) and fingerprint(args.finetune) == base_hash
        (root/'COMPLETE').touch()
        print('BRIER_V2_COMPLETE', flush=True)
    except Exception as error:
        (root/'failure.json').write_text(json.dumps(dict(error=repr(error)), indent=2))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(parents=[utils.get_args_parser()])
    parser.set_defaults(dataset='CSL_Daily',task='SLT',max_length=100000,batch_size=1,
        future_aware=True,future_mask_count=0,epochs=5,lr=1e-4,seed=42,finetune=str(BASE))
    parser.add_argument('--gpu',type=int,default=6,help='Physical GPU; CUDA_VISIBLE_DEVICES must match')
    parser.add_argument('--policy-batch-size',type=int,default=16)
    parser.add_argument('--policy-arch',choices=['mlp','transformer','cross_attention'],default='mlp')
    parser.add_argument('--lambda-reg',type=float,default=.05)
    parser.add_argument('--bn-epsilon',type=float,default=1e-5)
    parser.add_argument('--smoke',action='store_true')
    main(parser.parse_args())
