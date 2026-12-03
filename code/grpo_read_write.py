"""Group-relative optimization of READ/WRITE only; Uni-Sign stays frozen."""

import argparse
import json
import math
import os
from pathlib import Path

import torch
from torch import nn
from torch.distributions import Bernoulli
from torch.utils.data import DataLoader, Subset

import utils
from adaptive_read_write import (decision_features, encoder_context, fingerprint, loader)
from external_metrics.sacrebleu import sentence_chrf
from future_context import load_unisign_checkpoint
from models import Uni_Sign
from streaming_eval import decode_text
from streaming_metrics import average_lagging, normalized_erasure


class ReadWritePolicy(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(width * 4 + 5),
                                 nn.Linear(width * 4 + 5, 128), nn.GELU(), nn.Linear(128, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, features):
        return self.net(features.float()).squeeze(-1)


def group_advantages(rewards):
    rewards = torch.as_tensor(rewards, dtype=torch.float32)
    if rewards.ndim != 1 or len(rewards) < 2 or not torch.isfinite(rewards).all():
        raise ValueError('GRPO needs at least two finite rewards')
    return (rewards - rewards.mean()) / rewards.std(unbiased=False).clamp_min(1e-8)


def clipped_objective(logits, actions, old_log_probs, advantage, clip=.2):
    distribution = Bernoulli(logits=logits)
    ratio = (distribution.log_prob(actions) - old_log_probs).exp()
    surrogate = torch.minimum(ratio * advantage,
                              ratio.clamp(1 - clip, 1 + clip) * advantage)
    return -surrogate.mean(), distribution.entropy().mean(), (ratio - 1).abs().mean()


def canonical(text):
    return ''.join(text.replace('，', ',').replace('？', '?').split())


def trajectory_reward(record, reference, latency_weight):
    """chrF is [0,1]; lateness discounts quality instead of rewarding empty output."""
    if not 0 <= latency_weight < 1:
        raise ValueError('latency_weight must be in [0,1)')
    prediction = canonical(record['prediction'])
    quality = float(sentence_chrf(prediction, canonical(reference)).score) if prediction else 0.
    # This repository's vendored chrF returns [0,1], unlike current sacrebleu.
    if not math.isfinite(quality) or not 0 <= quality <= 1 + 1e-6:
        raise ValueError('Unexpected chrF scale')
    steps = record['steps']
    final = canonical(steps[-1]['visible'])
    # Charge each final character until its exact final prefix is visible. This
    # also handles SentencePiece decoding changes across token boundaries.
    times = []
    for index in range(len(final)):
        last_bad = max((i for i, s in enumerate(steps)
                        if not canonical(s['visible']).startswith(final[:index + 1])), default=-1)
        times.append(steps[last_bad + 1]['frames'])
    delay = sum(times) / (len(times) * record['frames']) if times else 1.
    reward = quality * (1 - latency_weight * delay)
    if record['truncated']:
        reward = -1.
    return dict(reward=reward, chrf=quality, mean_character_commit_fraction=delay)


class FrozenEnvironment:
    """One raw video; lazily share identical observed prefixes across a group."""
    def __init__(self, model, raw, device, read_stride):
        self.model, self.raw, self.device = model, raw, device
        self.total = int(raw['src_length_batch'][0])
        self.stride = read_stride
        self.contexts, self.candidates = {}, {}

    @torch.no_grad()
    def observe(self, end, committed, last_write):
        if end not in self.contexts:
            context = encoder_context(self.model, self.raw, end, self.device)
            hidden = context['encoder_outputs'].last_hidden_state
            # Pose encoder has stride 1; the final `end` positions are real pose.
            pose = hidden[:, -end:]
            if pose.shape[1] != end:
                raise ValueError('Unexpected pose temporal mapping')
            visual = torch.cat([pose.float().mean(1), pose[:, -1].float()], -1)
            self.contexts[end] = context, visual
        key = end, tuple(committed)
        if key not in self.candidates:
            context, visual = self.contexts[end]
            start = self.model.mt5_model.config.decoder_start_token_id
            ids = torch.tensor([[start] + committed], device=self.device)
            features, candidate = decision_features(self.model, context, ids)
            self.candidates[key] = torch.cat([features[:, -1], visual], -1), int(candidate[0, -1])
        features, candidate = self.candidates[key]
        observed_state = features.new_tensor([[end / 30., (end - last_write) / 30., len(committed) / 32.]])
        return torch.cat([features, observed_state], -1).detach(), candidate


@torch.no_grad()
def rollout(env, policy, args, sample=False, control=False):
    end = min(env.stride, env.total)
    committed, steps, features, actions, log_probs = [], [], [], [], []
    action_frames = []
    last_write, eos_frame, truncated = 0, None, False
    eos = env.model.mt5_tokenizer.eos_token_id
    # Each transition either advances input or appends a token/EOS; no idle loop.
    while True:
        state, candidate = env.observe(end, committed, last_write)
        forced = end == env.total
        if forced or control:
            write = True
        else:
            distribution = Bernoulli(logits=policy(state) / getattr(args, 'sampling_temperature', 1.))
            action = distribution.sample() if sample else (distribution.probs > .5).float()
            write = bool(action.item())
            features.append(state.cpu())
            actions.append(float(write))
            log_probs.append(float(distribution.log_prob(action).item()))
            action_frames.append(end)
        if write:
            if candidate == eos:
                eos_frame = end
            else:
                committed.append(candidate)
                last_write = end
                truncated = len(committed) >= args.max_new_tokens
        steps.append(dict(frames=end, action='WRITE' if write else 'READ', forced=forced,
                          visible_tokens=list(committed), visible=decode_text(env.model.mt5_tokenizer, committed)))
        if eos_frame is not None or truncated:
            break
        if not write or (control and not forced):
            end = min(env.total, end + env.stride)
    # Keep the true video end for AL even if the sentence terminates early.
    if steps[-1]['frames'] != env.total:
        steps.append(dict(frames=env.total, action='FINISHED', forced=True,
                          visible_tokens=list(committed), visible=steps[-1]['visible']))
    record = dict(name=env.raw['name_batch'][0], frames=env.total,
                  prediction=steps[-1]['visible'], steps=steps, eos_frame=eos_frame, truncated=truncated)
    trajectory = dict(features=torch.cat(features) if features else None,
                      actions=torch.tensor(actions), old_log_probs=torch.tensor(log_probs),
                      frames=torch.tensor(action_frames))
    return record, trajectory


def summarize(records, args):
    refs = [r['reference'] for r in records]
    preds = [r['prediction'] for r in records]
    if getattr(args, 'dataset', 'CSL_Daily') == 'CSL_Daily':
        refs = [' '.join(canonical(text)) for text in refs]
        preds = [' '.join(canonical(text)) for text in preds]
    # The existing ROUGE implementation rejects empty strings; empty predictions
    # receive zero ROUGE, not an invented token that changes BLEU.
    from SLRT_metrics import sableu
    from external_metrics.iterative_rouge import rouge_l_f
    scores = sableu(refs, preds, tokenizer='13a')
    rouge = sum(rouge_l_f(p, r) if p and r else 0.
                for p, r in zip(preds, refs)) / len(records) * 100
    scores.update(rouge=rouge, samples=len(records),
                  reward=sum(r['reward'] for r in records) / len(records),
                  chrf=sum(r['chrf'] for r in records) / len(records),
                  mean_character_commit_fraction=sum(r['mean_character_commit_fraction'] for r in records) / len(records),
                  early_eos_samples=sum(r['eos_frame'] is not None and r['eos_frame'] < r['frames'] for r in records),
                  truncated_samples=sum(r['truncated'] for r in records))
    for key, characters in [('al_ms', False), ('character_al_ms', True)]:
        scores[key] = sum(average_lagging([list(canonical(s['visible'])) if characters else s['visible_tokens']
                                          for s in r['steps']],
                                         [s['frames'] for s in r['steps']], args.fps)
                          for r in records) / len(records)
    scores['ne'] = sum(normalized_erasure([s['visible_tokens'] for s in r['steps']]) for r in records) / len(records)
    return scores


def evaluate(args, model, policy, device, split, limit, output, control=False):
    data, _ = loader(args, split, limit)
    policy.eval()
    records = []
    with (output / 'samples.jsonl').open('x') as handle:
        for index, (raw, target) in enumerate(data):
            env = FrozenEnvironment(model, raw, device, args.read_stride)
            record, _ = rollout(env, policy, args, control=control)
            record['reference'] = target['gt_sentence'][0]
            record.update(trajectory_reward(record, record['reference'], args.latency_weight))
            records.append(record)
            handle.write(json.dumps(record, ensure_ascii=False) + '\n')
            handle.flush()
            if index % 20 == 0 or index + 1 == len(data):
                print(f'[{index + 1}/{len(data)}] {record["name"]}: {record["prediction"]}', flush=True)
            del env
    stats = summarize(records, args)
    (output / 'summary.json').write_text(json.dumps(stats, indent=2))
    return stats


def train(args, model, policy, device, output):
    full_data, _ = loader(args, 'train')
    generator = torch.Generator().manual_seed(args.seed)
    indices = torch.randperm(len(full_data.dataset), generator=generator).tolist()
    if args.train_limit:
        indices = indices[:args.train_limit]
    (output / 'train_indices.json').write_text(json.dumps(indices))
    data = DataLoader(Subset(full_data.dataset, indices), batch_size=1, shuffle=True,
                      collate_fn=full_data.collate_fn, num_workers=0, generator=generator)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.policy_lr, weight_decay=1e-4)
    model_hash = fingerprint(args.finetune)
    best = -float('inf')
    updates = 0
    for epoch in range(args.epochs):
        totals = dict(groups=0, zero_variance_groups=0, decisions=0, reward=0., loss=0.,
                      early_eos=0, truncated=0, max_gradient_norm=0.)
        for index, (raw, target) in enumerate(data):
            policy.eval()
            env = FrozenEnvironment(model, raw, device, args.read_stride)
            trajectories, rewards = [], []
            for _ in range(args.group_size):
                record, trajectory = rollout(env, policy, args, sample=True)
                record['reference'] = target['gt_sentence'][0]
                record.update(trajectory_reward(record, record['reference'], args.latency_weight))
                rewards.append(record['reward'])
                totals['early_eos'] += int(record['eos_frame'] is not None and record['eos_frame'] < record['frames'])
                totals['truncated'] += int(record['truncated'])
                if index == 0:
                    with (output / f'epoch{epoch + 1}_first_group.jsonl').open('a') as handle:
                        handle.write(json.dumps(record, ensure_ascii=False) + '\n')
                trajectories.append(trajectory)
            del env
            advantage = group_advantages(rewards).to(device)
            totals['groups'] += 1
            totals['reward'] += sum(rewards) / len(rewards)
            if advantage.abs().max() == 0:
                totals['zero_variance_groups'] += 1
            policy.train()
            active = [(i, t) for i, t in enumerate(trajectories) if t['features'] is not None]
            group_loss = 0.
            if active and advantage.abs().max() > 0:
                for _ in range(args.policy_updates):
                    optimizer.zero_grad(set_to_none=True)
                    losses = []
                    for i, trajectory in active:
                        logits = policy(trajectory['features'].to(device))
                        loss, _, _ = clipped_objective(logits, trajectory['actions'].to(device),
                                                      trajectory['old_log_probs'].to(device), advantage[i])
                        losses.append(loss)
                    loss = torch.stack(losses).sum() / args.group_size
                    if not torch.isfinite(loss):
                        raise RuntimeError('Non-finite GRPO loss')
                    loss.backward()
                    norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), 1., error_if_nonfinite=True)
                    totals['max_gradient_norm'] = max(totals['max_gradient_norm'], float(norm))
                    optimizer.step()
                    updates += 1
                    group_loss = float(loss.detach())
            totals['loss'] += group_loss
            totals['decisions'] += sum(len(t['actions']) for t in trajectories)
            assert all(p.grad is None for p in model.parameters()), 'Frozen base acquired gradients'
            if index % 10 == 0:
                print(f'epoch={epoch + 1}/{args.epochs} group={index + 1}/{len(data)} '
                      f'rewards={rewards} updates={updates} loss={group_loss:.5f}', flush=True)
        dev_output = output / f'dev_epoch{epoch + 1}'
        dev_output.mkdir()
        stats = evaluate(args, model, policy, device, 'dev', args.dev_limit, dev_output)
        stats.update(epoch=epoch + 1, optimizer_updates=updates, train=totals)
        state = dict(policy=policy.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch + 1,
                     args=vars(args), base_sha256=model_hash, dev=stats)
        torch.save(state, output / 'last_policy.pth')
        if stats['reward'] > best:
            best = stats['reward']
            torch.save(state, output / 'best_policy.pth')
        with (output / 'train.jsonl').open('a') as handle:
            handle.write(json.dumps(stats) + '\n')
        print(json.dumps(stats), flush=True)


def main(args):
    if (args.dataset != 'CSL_Daily' or args.rgb_support or args.future_mask_count
            or not args.future_aware or args.max_length != 100000 or args.freeze_decoder
            or args.distill_weight or args.future_prediction_weight):
        raise ValueError('GRPO experiment requires strict all-frame pose-only, no masks/distillation')
    if (args.read_stride < 1 or args.group_size < 2 or args.policy_updates < 1 or args.epochs < 1
            or args.policy_lr <= 0 or not 0 <= args.latency_weight < 1 or args.fps != 30
            or args.max_new_tokens < 1 or args.dev_limit < 1 or args.train_limit < 0 or args.limit < 0):
        raise ValueError('Invalid GRPO configuration')
    if int(os.environ.get('WORLD_SIZE', '1')) != 1:
        raise ValueError('Pilot uses one GPU for training; second GPU runs matched control')
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'args.json').write_text(json.dumps(vars(args), indent=2))
    utils.set_seed(args.seed)
    device = torch.device('cuda', 0)
    model = Uni_Sign(args).to(device).eval().requires_grad_(False)
    state = torch.load(args.finetune, map_location='cpu')
    load_unisign_checkpoint(model, state['model'])
    del state
    policy = ReadWritePolicy(model.mt5_model.config.d_model).to(device)
    if args.mode == 'train':
        train(args, model, policy, device, output)
    else:
        if args.mode == 'eval':
            checkpoint = torch.load(args.policy_checkpoint, map_location='cpu')
            if checkpoint['base_sha256'] != fingerprint(args.finetune):
                raise ValueError('Policy/base checkpoint mismatch')
            policy.load_state_dict(checkpoint['policy'], strict=True)
            for key in ['read_stride', 'latency_weight', 'max_new_tokens', 'fps']:
                if checkpoint['args'][key] != getattr(args, key):
                    raise ValueError(f'Policy evaluation configuration changed: {key}')
        print(json.dumps(evaluate(args, model, policy, device, args.split, args.limit, output,
                                  control=args.mode == 'control')), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(parents=[utils.get_args_parser()])
    parser.set_defaults(dataset='CSL_Daily', task='SLT', future_aware=True,
                        future_mask_count=0, max_length=100000, epochs=3)
    parser.add_argument('--mode', choices=['train', 'eval', 'control'], required=True)
    parser.add_argument('--policy-checkpoint', default='')
    parser.add_argument('--policy-lr', type=float, default=1e-4)
    parser.add_argument('--group-size', type=int, default=4)
    parser.add_argument('--policy-updates', type=int, default=2)
    parser.add_argument('--latency-weight', type=float, default=.2)
    parser.add_argument('--read-stride', type=int, default=5)
    parser.add_argument('--max-new-tokens', type=int, default=100)
    parser.add_argument('--fps', type=float, default=30.)
    parser.add_argument('--train-limit', type=int, default=512)
    parser.add_argument('--dev-limit', type=int, default=60)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--split', choices=['dev', 'test'], default='test')
    main(parser.parse_args())
