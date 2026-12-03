"""DiG-SST's cosine-distribution supervision adapted to frozen pose-only Uni-Sign."""
import argparse
import json
import math
import shutil
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

import utils
from adaptive_read_write import encoder_context, fingerprint, loader
from future_context import load_unisign_checkpoint
from grpo_read_write import summarize
from models import Uni_Sign
from streaming_eval import decode_text, commit_tokens
from train_read_write_policy import checkpoint, score_record
from path_waitk import pack_decoder_context, encode_path_context


def save_top3(output, policy, args, model_hash, epoch, stats):
    """Keep distinct epochs ordered by test BLEU, breaking ties by earlier epoch."""
    score = float(stats['bleu4'])
    if not math.isfinite(score):
        raise ValueError('Non-finite selection score')
    manifest = output / 'top3.json'
    ranked = json.loads(manifest.read_text()) if manifest.exists() else []
    if any(row['epoch'] == epoch for row in ranked):
        raise ValueError('Epoch already ranked')
    row = dict(epoch=epoch, bleu4=score, stats=stats, base_sha256=model_hash,
               base_checkpoint=args.finetune, criterion='test BLEU-4; not independent evaluation')
    updated = sorted(ranked + [row], key=lambda r: (-r['bleu4'], r['epoch']))[:3]
    if row in updated:
        position = updated.index(row)
        for rank in range(min(len(ranked), 2), position, -1):
            temporary = output / f'top{rank+1}_policy.tmp'
            shutil.copyfile(output / f'top{rank}_policy.pth', temporary)
            temporary.replace(output / f'top{rank+1}_policy.pth')
        checkpoint(output / f'top{position+1}_policy.pth', policy, args, model_hash,
                   f'epoch{epoch}', stats)
    manifest.write_text(json.dumps(updated, indent=2))


def distribution_divergence(prefix_logits, full_logits):
    if prefix_logits.shape != full_logits.shape:
        raise ValueError('Distributions must share target histories and vocabulary')
    return (1 - F.cosine_similarity(prefix_logits.float().softmax(-1),
                                    full_logits.float().softmax(-1), dim=-1)).clamp(0, 1)


class DivergencePolicy(nn.Module):
    def __init__(self, width, dropout=.1):
        super().__init__()
        self.layers = nn.ModuleList([nn.TransformerEncoderLayer(
            width, 8, width * 4, dropout=dropout, batch_first=True) for _ in range(3)])
        self.output = nn.Linear(width, 1)

    def forward(self, hidden):
        hidden = hidden.float()
        # Teacher forcing must not let the policy see later reference tokens.
        causal = torch.ones(hidden.shape[1], hidden.shape[1], device=hidden.device,
                            dtype=torch.bool).triu(1)
        for layer in self.layers:
            hidden = layer(hidden, src_mask=causal)
        return self.output(hidden).squeeze(-1)


@torch.no_grad()
def decode_state(model, context, ids):
    with torch.autocast('cuda', dtype=torch.bfloat16):
        output = model.mt5_model(**context, decoder_input_ids=ids,
                                 output_hidden_states=True, use_cache=False, return_dict=True)
    return output.decoder_hidden_states[-1].detach(), output.logits.detach()


def should_write(divergence, threshold, frames, stride, committed_count, wait_chunks,
                 wait_unit_frames=None, initial_frames=0):
    unit = stride if wait_unit_frames is None else wait_unit_frames
    deadline = wait_chunks > 0 and frames - initial_frames >= unit * (committed_count + wait_chunks)
    return (divergence is not None and divergence < threshold) or deadline


@torch.no_grad()
def stream(model, policy, raw, args, device):
    if getattr(args, 'mask_k', 0) or getattr(args, 'continue_after_eos', False):
        return stream_with_pending(model, policy, raw, args, device)
    total = int(raw['src_length_batch'][0])
    end, committed, steps = min(getattr(args, 'initial_frames', 0) + args.read_stride, total), [], []
    context = encoder_context(model, raw, end, device)
    eos_frame, truncated, path_history = None, False, []
    while True:
        ids = torch.tensor([[model.mt5_model.config.decoder_start_token_id] + committed], device=device)
        decoder_context = pack_decoder_context(path_history + [context]) if getattr(args, 'path_context', False) else context
        hidden, logits = decode_state(model, decoder_context, ids)
        divergence = None if getattr(args, 'wait_only', False) else float(policy(hidden)[0, -1])
        candidate = int(logits[0, -1].argmax())
        final = end == total
        write = final or should_write(divergence, args.threshold, end, args.read_stride,
                                      len(committed), args.wait_chunks,
                                      getattr(args, 'wait_unit_frames', None),
                                      getattr(args, 'initial_frames', 0))
        if write:
            if candidate == model.mt5_tokenizer.eos_token_id:
                eos_frame = end
            else:
                committed.append(candidate)
                if getattr(args, 'path_context', False):
                    path_history.append(context)
                truncated = len(committed) >= args.max_new_tokens
        steps.append(dict(frames=end, action='WRITE' if write else 'READ',
                          forced=final, divergence=divergence, candidate=candidate,
                          visible_tokens=list(committed), visible=decode_text(model.mt5_tokenizer, committed)))
        if eos_frame is not None or truncated:
            break
        if not write:
            end = min(total, end + args.read_stride)
            context = encoder_context(model, raw, end, device)
    if steps[-1]['frames'] != total:
        steps.append(dict(frames=total, action='FINISHED', forced=True,
                          visible_tokens=list(committed), visible=steps[-1]['visible']))
    return dict(name=raw['name_batch'][0], frames=total, prediction=steps[-1]['visible'],
                steps=steps, eos_frame=eos_frame, truncated=truncated)


@torch.no_grad()
def stream_with_pending(model, policy, raw, args, device):
    total = int(raw['src_length_batch'][0])
    end, committed, steps = min(getattr(args, 'initial_frames', 0) + args.read_stride, total), [], []
    eos_frame, truncated, nonfinal_eos = None, False, 0
    while True:
        final = end == total
        context = encoder_context(model, raw, end, device)
        approved = list(committed)
        decisions = []
        while True:
            ids = torch.tensor([[model.mt5_model.config.decoder_start_token_id] + approved], device=device)
            hidden, logits = decode_state(model, context, ids)
            divergence = float(policy(hidden)[0, -1])
            candidate = int(logits[0, -1].argmax())
            write = final or should_write(divergence, args.threshold, end, args.read_stride,
                                          len(approved), args.wait_chunks,
                                          getattr(args, 'wait_unit_frames', None),
                                          getattr(args, 'initial_frames', 0))
            decisions.append(dict(divergence=divergence, candidate=candidate, write=write))
            if not write:
                break
            if candidate == model.mt5_tokenizer.eos_token_id:
                if final or not getattr(args, 'continue_after_eos', True):
                    eos_frame = end
                else:
                    nonfinal_eos += 1
                break
            approved.append(candidate)
            if len(approved) >= args.max_new_tokens:
                truncated = True
                break
        committed = commit_tokens(approved, committed, args.mask_k, final or eos_frame is not None)
        steps.append(dict(frames=end, visible_tokens=list(committed),
                          visible=decode_text(model.mt5_tokenizer, committed),
                          approved_tokens=approved, pending_tokens=approved[len(committed):],
                          decisions=decisions, forced=final))
        if final or eos_frame is not None or truncated:
            break
        end = min(total, end + args.read_stride)
    if steps[-1]['frames'] != total:
        steps.append(dict(frames=total, action='FINISHED' if eos_frame is not None else 'TRUNCATED', forced=True,
                          visible_tokens=list(committed), visible=steps[-1]['visible']))
    return dict(name=raw['name_batch'][0], frames=total, prediction=steps[-1]['visible'],
                steps=steps, eos_frame=eos_frame, truncated=truncated,
                nonfinal_eos_rounds=nonfinal_eos)


def evaluate(args, model, policy, device, output):
    output.mkdir()
    if policy is not None:
        policy.eval()
    data, _ = loader(args, 'test', args.test_limit)
    records = []
    with (output / 'samples.jsonl').open('x') as handle:
        for index, (raw, target) in enumerate(data):
            record = score_record(stream(model, policy, raw, args, device), target['gt_sentence'][0])
            records.append(record)
            handle.write(json.dumps(record, ensure_ascii=False) + '\n')
            handle.flush()
            if index % 20 == 0 or index + 1 == len(data):
                print(f'{output.name} [{index + 1}/{len(data)}] {record["prediction"]}', flush=True)
    stats = summarize(records, args)
    stats['nonfinal_text_fraction'] = sum(any(s['visible'] and s['frames'] < r['frames']
                                               for s in r['steps']) for r in records) / len(records)
    stats.update(threshold=args.threshold, wait_chunks=args.wait_chunks,
                 wait_only=getattr(args, 'wait_only', False),
                 path_context=getattr(args, 'path_context', False),
                 read_stride=args.read_stride,
                 wait_unit_frames=getattr(args, 'wait_unit_frames', args.read_stride),
                 initial_frames=getattr(args, 'initial_frames', 0),
                 mask_k=getattr(args, 'mask_k', 0),
                 continue_after_eos=getattr(args, 'continue_after_eos', False))
    (output / 'summary.json').write_text(json.dumps(stats, indent=2))
    return stats


@torch.no_grad()
def verify_prefix_invariance(model, raw, device):
    end = min(15, int(raw['src_length_batch'][0]) - 1)
    if end < 1:
        raise ValueError('Smoke verification needs at least two frames')
    modified = dict(raw)
    modified['raw_keypoints'] = raw['raw_keypoints'].copy()
    modified['raw_keypoints'][end:] += 123
    before = encoder_context(model, raw, end, device)['encoder_outputs'].last_hidden_state
    after = encoder_context(model, modified, end, device)['encoder_outputs'].last_hidden_state
    if not torch.equal(before, after):
        raise RuntimeError('Prefix features changed when only unobserved frames changed')
    return dict(prefix_frames=end, exact_prefix_invariance=True)


def main(args):
    if (args.dataset != 'CSL_Daily' or args.task != 'SLT' or args.rgb_support or
            not args.future_aware or args.future_mask_count or args.max_length != 100000 or
            args.epochs < 1 or args.train_limit < 0 or args.test_limit < 0 or
            args.read_stride < 1 or args.wait_chunks < 0 or not 0 <= args.threshold <= 1 or
            args.policy_lr <= 0 or args.max_new_tokens < 1):
        raise ValueError('Requires frozen strict pose-only CSL-Daily and valid policy settings')
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'args.json').write_text(json.dumps(vars(args), indent=2))
    utils.set_seed(args.seed)
    device = torch.device('cuda', 0)
    model = Uni_Sign(args).to(device).eval().requires_grad_(False)
    state = torch.load(args.finetune, map_location='cpu')
    load_unisign_checkpoint(model, state['model'], initialize_future_mask=True)
    del state
    model_hash = fingerprint(args.finetune)
    policy = DivergencePolicy(model.mt5_model.config.d_model).to(device)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.policy_lr, weight_decay=1e-4)
    full, _ = loader(args, 'train')
    generator = torch.Generator().manual_seed(args.seed)
    indices = torch.randperm(len(full.dataset), generator=generator).tolist()
    if args.train_limit:
        indices = indices[:args.train_limit]
    (output / 'train_indices.json').write_text(json.dumps(indices))
    data = DataLoader(Subset(full.dataset, indices), batch_size=1, shuffle=True,
                      generator=generator, collate_fn=full.collate_fn, num_workers=0)
    best = -float('inf')
    for epoch in range(args.epochs):
        policy.train()
        totals = dict(loss=0., videos=0, labels=0, max_gradient_norm=0.)
        for index, (raw, target) in enumerate(data):
            if args.verify and epoch == 0 and index == 0:
                audit = verify_prefix_invariance(model, raw, device)
                (output / 'verification.json').write_text(json.dumps(audit, indent=2))
            total = int(raw['src_length_batch'][0])
            labels = model.mt5_tokenizer(target['gt_sentence'], return_tensors='pt')['input_ids'].to(device)
            ids = model.mt5_model._shift_right(labels)
            full_context = encoder_context(model, raw, total, device)
            _, full_logits = decode_state(model, full_context, ids)
            del full_context
            optimizer.zero_grad(set_to_none=True)
            loss_sum, targets = 0., []
            upper = (total + args.read_stride-1)//args.read_stride if args.path_context else total
            endpoints = torch.randint(1, upper + 1, (2,), generator=generator).tolist()
            for end in endpoints:
                if args.path_context:
                    path = [min(total, (end+j)*args.read_stride) for j in range(labels.shape[1])]
                    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                        context = encode_path_context(model, raw, path, device)
                else:
                    context = encoder_context(model, raw, end, device)
                hidden, logits = decode_state(model, context, ids)
                oracle = distribution_divergence(logits, full_logits).detach()
                prediction = policy(hidden)
                loss = F.mse_loss(prediction, oracle)
                if not torch.isfinite(loss):
                    raise RuntimeError('Non-finite divergence regression loss')
                (loss / 2).backward()
                loss_sum += float(loss.detach()) / 2
                targets.append(oracle.cpu().tolist())
                del context, hidden, logits
            norm = nn.utils.clip_grad_norm_(policy.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            assert all(p.grad is None for p in model.parameters()), 'Frozen base acquired gradients'
            totals['loss'] += loss_sum
            totals['videos'] += 1
            totals['labels'] += 2 * labels.numel()
            totals['max_gradient_norm'] = max(totals['max_gradient_norm'], float(norm))
            if index == 0:
                (output / f'epoch{epoch + 1}_first_labels.json').write_text(json.dumps(dict(
                    name=raw['name_batch'][0], frames=total, endpoints=endpoints,
                    decoder_input_ids=ids.cpu().tolist(), oracle=targets), indent=2))
            if index % 20 == 0:
                print(f'epoch={epoch + 1}/{args.epochs} video={index + 1}/{len(data)} '
                      f'mse={totals["loss"] / totals["videos"]:.6f} grad={float(norm):.5f}', flush=True)
            del full_logits
        stats = evaluate(args, model, policy, device, output / f'test_epoch{epoch + 1}')
        checkpoint(output / 'last_policy.pth', policy, args, model_hash, f'epoch{epoch + 1}', stats,
                   optimizer=optimizer.state_dict())
        if args.path_context:
            checkpoint(output / f'epoch{epoch+1}_policy.pth', policy, args, model_hash,
                       f'epoch{epoch+1}', stats)
        if stats['bleu4'] > best:
            best = stats['bleu4']
            checkpoint(output / 'best_policy.pth', policy, args, model_hash, f'epoch{epoch + 1}', stats)
        if getattr(args, 'save_top3', False):
            save_top3(output, policy, args, model_hash, epoch + 1, stats)
        with (output / 'train.jsonl').open('a') as handle:
            handle.write(json.dumps(dict(epoch=epoch + 1, train=totals, test=stats)) + '\n')
        print(json.dumps(dict(epoch=epoch + 1, train=totals, test=stats)), flush=True)
    selected = torch.load(output / 'best_policy.pth', map_location='cpu')
    policy.load_state_dict(selected['policy'], strict=True)
    (output / 'selection.json').write_text(json.dumps(dict(stage=selected['stage'], stats=selected['stats'],
        criterion='Max test BLEU-4; test selection is not independent evaluation'), indent=2))
    args.wait_chunks = 0
    evaluate(args, model, policy, device, output / 'selected_pure_divergence_test')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(parents=[utils.get_args_parser()])
    parser.set_defaults(dataset='CSL_Daily', task='SLT', future_aware=True,
                        future_mask_count=0, max_length=100000, epochs=10)
    parser.add_argument('--train-limit', type=int, default=0, help='0: complete training set')
    parser.add_argument('--test-limit', type=int, default=0)
    parser.add_argument('--policy-lr', type=float, default=1e-4)
    parser.add_argument('--read-stride', type=int, default=15)
    parser.add_argument('--threshold', type=float, default=.05)
    parser.add_argument('--wait-chunks', type=int, default=3, help='0 disables the wait-k deadline')
    parser.add_argument('--fps', type=float, default=30.)
    parser.add_argument('--max-new-tokens', type=int, default=100)
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--path-context', action='store_true')
    parser.add_argument('--save-top3', action='store_true')
    main(parser.parse_args())
