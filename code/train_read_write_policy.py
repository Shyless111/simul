"""Helpful-wait supervision, then delay-constrained GRPO for a frozen Uni-Sign."""

import argparse
import json
import os
from pathlib import Path

import torch
from torch import nn
from torch.distributions import Bernoulli
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset, TensorDataset

import utils
from adaptive_read_write import fingerprint, loader
from future_context import load_unisign_checkpoint
from grpo_read_write import (FrozenEnvironment, ReadWritePolicy, clipped_objective,
                             group_advantages, rollout, summarize, trajectory_reward)
from models import Uni_Sign
from streaming_eval import commit_tokens, decode_text


def helpful_wait_label(current, future, target):
    if current == target:
        return 1
    if future == target:
        return 0
    return None


def collect_supervision(env, target, lookahead):
    """Reference history advances only on a correct current prediction."""
    end, position, last_write = min(env.stride, env.total), 0, 0
    features, labels, audit = [], [], []
    while end < env.total and position < len(target):
        state, current = env.observe(end, target[:position], last_write)
        future_end = min(env.total, end + lookahead)
        future = current if current == target[position] else env.observe(
            future_end, target[:position], last_write)[1]
        label = helpful_wait_label(current, future, target[position])
        audit.append(dict(frames=end, target_position=position, future_end=future_end,
                          current=current, future=future, target=target[position], label=label))
        if label is not None:
            features.append(state.cpu())
            labels.append(float(label))
        if current == target[position]:
            last_write = end
            position += 1
        else:
            end = min(env.total, end + env.stride)
    return features, labels, audit


def constrained_reward(quality, delay, dual, budget, truncated=False):
    if not 0 < budget < 1 or dual < 0:
        raise ValueError('Invalid latency constraint')
    return -1. - dual if truncated else quality - dual * (delay - budget)


def update_dual(dual, delay, budget, rate):
    return max(0., dual + rate * (delay - budget))


def feasible(stats, offline_quality, args):
    return (stats['mean_character_commit_fraction'] <= args.delay_budget
            and stats['chrf'] >= args.quality_retention * offline_quality
            and stats['truncated_samples'] == 0
            and stats['nonfinal_text_fraction'] > 0)


def score_record(record, reference):
    for previous, current in zip(record['steps'], record['steps'][1:]):
        if (current['visible_tokens'][:len(previous['visible_tokens'])] != previous['visible_tokens']
                or not current['visible'].startswith(previous['visible'])):
            raise RuntimeError('Committed subtitle changed')
    record['reference'] = reference
    record.update(trajectory_reward(record, reference, 0.))
    return record


@torch.no_grad()
def masked_trajectory(env, policy, args, sample=False):
    """Re-generate withheld candidates at each READ; committed tokens stay fixed."""
    mask_k = getattr(args, 'mask_k', 0)
    if mask_k == 0:
        return rollout(env, policy, args, sample=sample)
    end, last_write = min(env.stride, env.total), 0
    committed, steps = [], []
    states, actions, old_log_probs, action_frames = [], [], [], []
    eos = env.model.mt5_tokenizer.eos_token_id
    truncated, eos_frame = False, None
    while True:
        final = end == env.total
        approved = list(committed)
        candidate_last_write = last_write
        decisions = []
        while True:
            state, candidate = env.observe(end, approved, candidate_last_write)
            distribution = Bernoulli(logits=policy(state))
            probability = float(distribution.probs.item())
            action = distribution.sample() if sample and not final else (distribution.probs > .5).float()
            write = final or bool(action.item())
            # Nonfinal EOS ends this round regardless of the sampled action:
            # it has no controllable transition and must not get policy credit.
            if not final and candidate != eos:
                states.append(state.cpu())
                actions.append(float(action.item()))
                old_log_probs.append(float(distribution.log_prob(action).item()))
                action_frames.append(end)
            decisions.append(dict(candidate=candidate, p_write=probability, write=write))
            if not write or candidate == eos:
                if final and candidate == eos:
                    eos_frame = end
                break
            approved.append(candidate)
            candidate_last_write = end
            if len(approved) >= args.max_new_tokens:
                truncated = True
                break
        previous_length = len(committed)
        committed = commit_tokens(approved, committed, mask_k, final)
        if len(committed) > previous_length:
            last_write = end
        steps.append(dict(frames=end, visible_tokens=list(committed),
                          visible=decode_text(env.model.mt5_tokenizer, committed),
                          approved_tokens=approved, pending_tokens=approved[len(committed):],
                          decisions=decisions, forced=final))
        if final or truncated:
            break
        end = min(env.total, end + env.stride)
    if steps[-1]['frames'] != env.total:
        steps.append(dict(frames=env.total, visible_tokens=list(committed),
                          visible=steps[-1]['visible'], action='TRUNCATED', forced=True))
    record = dict(name=env.raw['name_batch'][0], frames=env.total, prediction=steps[-1]['visible'],
                  steps=steps, eos_frame=eos_frame, truncated=truncated)
    trajectory = dict(features=torch.cat(states) if states else None, actions=torch.tensor(actions),
                      old_log_probs=torch.tensor(old_log_probs), frames=torch.tensor(action_frames))
    return record, trajectory


def masked_rollout(env, policy, args):
    return masked_trajectory(env, policy, args)[0]


def evaluate(args, model, policy, device, output, split='dev', limit=None, offline=False):
    data, _ = loader(args, split, args.dev_limit if limit is None else limit)
    output.mkdir()
    records = []
    policy.eval()
    read_only = lambda features: features.new_full((features.shape[0],), -100.)
    with (output / 'samples.jsonl').open('x') as handle:
        for index, (raw, target) in enumerate(data):
            env = FrozenEnvironment(model, raw, device, args.read_stride)
            if offline:
                env.stride = env.total
            record = (rollout(env, read_only, args)[0] if offline
                      else masked_rollout(env, policy, args))
            records.append(score_record(record, target['gt_sentence'][0]))
            handle.write(json.dumps(record, ensure_ascii=False) + '\n')
            handle.flush()
            if index % 20 == 0 or index + 1 == len(data):
                print(f'{output.name} [{index + 1}/{len(data)}] {record["prediction"]}', flush=True)
            del env
    stats = summarize(records, args)
    if getattr(args, 'objective', '') == 'x2_segment':
        from x2_commit_credit import edit_error_summary
        stats.update(edit_error_summary(records))
    stats['mask_k'] = getattr(args, 'mask_k', 0)
    stats['nonfinal_text_fraction'] = sum(any(s['visible'].strip() and s['frames'] < r['frames']
                                               for s in r['steps']) for r in records) / len(records)
    (output / 'summary.json').write_text(json.dumps(stats, indent=2))
    return stats


def checkpoint(path, policy, args, model_hash, stage, stats, **extra):
    temporary = path.with_suffix('.tmp')
    torch.save(dict(policy=policy.state_dict(), args=vars(args), base_sha256=model_hash,
                    stage=stage, stats=stats, **extra), temporary)
    os.replace(temporary, path)


def train(args, model, policy, device, output):
    model_hash = fingerprint(args.finetune)
    data, _ = loader(args, 'train')
    generator = torch.Generator().manual_seed(args.seed)
    indices = torch.randperm(len(data.dataset), generator=generator).tolist()[:args.train_limit]
    (output / 'train_indices.json').write_text(json.dumps(indices))
    data = DataLoader(Subset(data.dataset, indices), batch_size=1, shuffle=False,
                      collate_fn=data.collate_fn, num_workers=0)
    all_features, all_labels, offline_train_quality = [], [], []
    counts = dict(write=0, read=0, unknown=0)
    with (output / 'supervision_audit.jsonl').open('x') as handle:
        for index, (raw, text) in enumerate(data):
            env = FrozenEnvironment(model, raw, device, args.read_stride)
            target = model.mt5_tokenizer(text['gt_sentence'][0], return_tensors='pt')['input_ids'][0].tolist()
            features, labels, audit = collect_supervision(env, target, args.label_lookahead)
            env.stride = env.total
            offline_record, _ = rollout(env, lambda x: x.new_full((x.shape[0],), -100.), args)
            offline_train_quality.append(score_record(offline_record, text['gt_sentence'][0])['chrf'])
            all_features.extend(features)
            all_labels.extend(labels)
            counts['write'] += labels.count(1.)
            counts['read'] += labels.count(0.)
            counts['unknown'] += sum(s['label'] is None for s in audit)
            handle.write(json.dumps(dict(name=raw['name_batch'][0], decisions=audit)) + '\n')
            handle.flush()
            if index % 10 == 0:
                print(f'collect={index + 1}/{len(data)} counts={counts}', flush=True)
            del env
    if not counts['write'] or not counts['read']:
        raise RuntimeError(f'Both READ and WRITE supervision required: {counts}')
    features, labels = torch.cat(all_features), torch.tensor(all_labels)
    (output / 'offline_train_quality.json').write_text(json.dumps(offline_train_quality))
    torch.save(dict(features=features, labels=labels, counts=counts), output / 'supervision.pth')
    batches = DataLoader(TensorDataset(features, labels), batch_size=256, shuffle=True, generator=generator)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.policy_lr, weight_decay=1e-4)
    # Equal total weight per class, computed from training labels only.
    class_weights = labels.new_tensor([len(labels) / (2 * counts['read']), len(labels) / (2 * counts['write'])])
    for epoch in range(args.supervised_epochs):
        policy.train()
        losses = []
        for batch_features, batch_labels in batches:
            optimizer.zero_grad(set_to_none=True)
            logits = policy(batch_features.to(device))
            weights = class_weights[batch_labels.long()].to(device)
            loss = (F.binary_cross_entropy_with_logits(logits, batch_labels.to(device), reduction='none') * weights).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
        print(f'warmup={epoch + 1}/{args.supervised_epochs} loss={sum(losses) / len(losses):.5f}', flush=True)
    del all_features, all_labels
    offline = evaluate(args, model, policy, device, output / 'offline_dev', offline=True)
    warmup = evaluate(args, model, policy, device, output / 'warmup_dev')
    checkpoint(output / 'warmup_policy.pth', policy, args, model_hash, 'warmup', warmup)
    anchor = ReadWritePolicy(model.mt5_model.config.d_model).to(device).eval().requires_grad_(False)
    anchor.load_state_dict(policy.state_dict())
    best_quality = -float('inf')

    def select(stats, stage):
        nonlocal best_quality
        stats['feasible'] = feasible(stats, offline['chrf'], args)
        if stats['feasible'] and stats['chrf'] > best_quality:
            best_quality = stats['chrf']
            checkpoint(output / 'best_policy.pth', policy, args, model_hash, stage, stats)

    select(warmup, 'warmup')
    print(json.dumps(dict(stage='warmup', counts=counts, dev=warmup, offline_dev=offline)), flush=True)
    # Reset optimizer moments when switching from class-weighted imitation to RL.
    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.rl_lr, weight_decay=1e-4)
    dual, quality_dual = args.initial_dual, 0.
    for epoch in range(args.epochs):
        order = torch.randperm(len(data.dataset), generator=generator).tolist()
        totals = dict(groups=0, zero_variance=0, updates=0, max_gradient_norm=0.)
        for index in order:
            raw, text = data.collate_fn([data.dataset[index]])
            env = FrozenEnvironment(model, raw, device, args.read_stride)
            policy.eval()
            trajectories, rewards, delays, qualities = [], [], [], []
            for _ in range(args.group_size):
                record, trajectory = rollout(env, policy, args, sample=True)
                score_record(record, text['gt_sentence'][0])
                delays.append(record['mean_character_commit_fraction'])
                qualities.append(record['chrf'])
                rewards.append(constrained_reward((1 + quality_dual) * record['chrf'], delays[-1], dual,
                                                  args.delay_budget, record['truncated']))
                trajectories.append(trajectory)
            del env
            advantages = group_advantages(rewards).to(device)
            policy.train()
            if advantages.abs().max() > 0:
                for _ in range(args.policy_updates):
                    optimizer.zero_grad(set_to_none=True)
                    losses = []
                    for advantage, trajectory in zip(advantages, trajectories):
                        if trajectory['features'] is None:
                            continue
                        states = trajectory['features'].to(device)
                        logits = policy(states)
                        objective, _, _ = clipped_objective(logits, trajectory['actions'].to(device),
                                                            trajectory['old_log_probs'].to(device), advantage)
                        with torch.no_grad():
                            reference_logits = anchor(states)
                        kl = torch.distributions.kl_divergence(Bernoulli(logits=logits),
                                                               Bernoulli(logits=reference_logits)).mean()
                        losses.append(objective + args.anchor_kl * kl)
                    if losses:
                        loss = torch.stack(losses).sum() / args.group_size
                        if not torch.isfinite(loss):
                            raise RuntimeError('Non-finite constrained GRPO loss')
                        loss.backward()
                        norm = nn.utils.clip_grad_norm_(policy.parameters(), 1., error_if_nonfinite=True)
                        optimizer.step()
                        totals['updates'] += 1
                        totals['max_gradient_norm'] = max(totals['max_gradient_norm'], float(norm))
            else:
                totals['zero_variance'] += 1
            dual = update_dual(dual, sum(delays) / len(delays), args.delay_budget, args.dual_lr)
            quality_dual = max(0., quality_dual + args.dual_lr * (
                args.quality_retention * offline_train_quality[index] - sum(qualities) / len(qualities)))
            assert all(p.grad is None for p in model.parameters())
            totals['groups'] += 1
            if totals['groups'] % 10 == 1:
                print(f'rl_epoch={epoch + 1}/{args.epochs} group={totals["groups"]}/{len(data)} '
                      f'delay_dual={dual:.4f} quality_dual={quality_dual:.4f} mean_delay={sum(delays) / len(delays):.4f} '
                      f'updates={totals["updates"]}', flush=True)
        stats = evaluate(args, model, policy, device, output / f'rl_dev_epoch{epoch + 1}')
        select(stats, f'rl_epoch{epoch + 1}')
        checkpoint(output / 'last_policy.pth', policy, args, model_hash, f'rl_epoch{epoch + 1}', stats,
                   optimizer=optimizer.state_dict(), dual=dual, quality_dual=quality_dual)
        with (output / 'train.jsonl').open('a') as handle:
            handle.write(json.dumps(dict(epoch=epoch + 1, dev=stats, train=totals, dual=dual,
                                         quality_dual=quality_dual)) + '\n')
        print(json.dumps(dict(stage='rl', epoch=epoch + 1, dev=stats, train=totals, dual=dual,
                              quality_dual=quality_dual)), flush=True)
    if not (output / 'best_policy.pth').exists():
        (output / 'NOT_FEASIBLE.json').write_text(json.dumps(dict(
            reason='No checkpoint meets dev delay budget and offline quality retention',
            offline_dev=offline, delay_budget=args.delay_budget, quality_retention=args.quality_retention), indent=2))
        print('NOT_FEASIBLE: no full test launched; inspect dev reports.', flush=True)
        return
    best = torch.load(output / 'best_policy.pth', map_location='cpu')
    policy.load_state_dict(best['policy'], strict=True)
    print(json.dumps(dict(selected_stage=best['stage'], selected_dev=best['stats'])), flush=True)
    test = evaluate(args, model, policy, device, output / 'test', split='test', limit=args.test_limit)
    print(json.dumps(dict(stage='test', stats=test)), flush=True)


def main(args):
    if (args.dataset != 'CSL_Daily' or args.task != 'SLT' or args.rgb_support or args.future_mask_count
            or not args.future_aware or args.max_length != 100000 or args.distill_weight
            or args.future_prediction_weight or int(os.environ.get('WORLD_SIZE', '1')) != 1):
        raise ValueError('This policy experiment requires single-GPU strict pose-only CSL-Daily')
    if (args.train_limit < 1 or args.dev_limit < 1 or args.test_limit < 0 or args.read_stride < 1
            or args.label_lookahead < 1 or args.group_size < 2 or args.supervised_epochs < 1 or args.epochs < 1
            or not 0 < args.delay_budget < 1 or not 0 < args.quality_retention <= 1
            or min(args.policy_lr, args.rl_lr, args.dual_lr) <= 0 or args.initial_dual < 0
            or args.anchor_kl < 0 or args.fps != 30 or args.max_new_tokens < 1 or args.policy_updates < 1
            or args.mask_k < 0 or (args.mode == 'train' and args.mask_k != 0)):
        raise ValueError('Invalid policy training configuration')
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
        state = torch.load(args.policy_checkpoint, map_location='cpu')
        if state['base_sha256'] != fingerprint(args.finetune):
            raise ValueError('Policy/base checkpoint mismatch')
        for key in ['read_stride', 'fps', 'max_new_tokens']:
            if state['args'][key] != getattr(args, key):
                raise ValueError(f'Evaluation configuration changed: {key}')
        policy.load_state_dict(state['policy'], strict=True)
        stats = evaluate(args, model, policy, device, output / 'evaluation', split=args.split,
                         limit=args.test_limit if args.split == 'test' else args.dev_limit)
        print(json.dumps(stats), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(parents=[utils.get_args_parser()])
    parser.set_defaults(dataset='CSL_Daily', task='SLT', future_aware=True,
                        future_mask_count=0, max_length=100000, epochs=3)
    parser.add_argument('--mode', choices=['train', 'eval'], default='train')
    parser.add_argument('--policy-checkpoint', default='')
    parser.add_argument('--split', choices=['dev', 'test'], default='test')
    parser.add_argument('--mask-k', type=int, default=0)
    parser.add_argument('--policy-lr', type=float, default=1e-4)
    parser.add_argument('--supervised-epochs', type=int, default=5)
    parser.add_argument('--rl-lr', type=float, default=2e-5)
    parser.add_argument('--read-stride', type=int, default=5)
    parser.add_argument('--label-lookahead', type=int, default=15)
    parser.add_argument('--group-size', type=int, default=4)
    parser.add_argument('--policy-updates', type=int, default=2)
    parser.add_argument('--delay-budget', type=float, default=.7)
    parser.add_argument('--quality-retention', type=float, default=.8)
    parser.add_argument('--initial-dual', type=float, default=1.)
    parser.add_argument('--dual-lr', type=float, default=.01)
    parser.add_argument('--anchor-kl', type=float, default=.02)
    parser.add_argument('--train-limit', type=int, default=512)
    parser.add_argument('--dev-limit', type=int, default=60)
    parser.add_argument('--test-limit', type=int, default=0)
    parser.add_argument('--max-new-tokens', type=int, default=100)
    parser.add_argument('--fps', type=float, default=30.)
    main(parser.parse_args())
