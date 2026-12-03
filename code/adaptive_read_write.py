"""Frozen Uni-Sign with a supervised next-token correctness READ/WRITE gate."""

import argparse
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, DistributedSampler, Subset
from torch.nn.parallel import DistributedDataParallel
from transformers.modeling_outputs import BaseModelOutput

import utils
from config import train_label_paths, dev_label_paths, test_label_paths
from datasets import StreamingPoseDataset
from models import Uni_Sign
from future_context import decoder_inputs, load_unisign_checkpoint
from streaming_eval import pose_prefix, chunk_endpoints, decode_text, commit_tokens
from streaming_metrics import average_lagging
from SLRT_metrics import translation_performance


class WriteGate(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(width * 2 + 2),
                                 nn.Linear(width * 2 + 2, 128), nn.GELU(), nn.Linear(128, 1))

    def forward(self, features):
        return self.net(features.float()).squeeze(-1)


def gate_features(hidden, logits, embedding):
    """All features depend on observed context and the candidate, not the label."""
    probabilities = logits.float().softmax(-1)
    confidence, candidate = probabilities.max(-1)
    entropy = -(probabilities * probabilities.clamp_min(1e-30).log()).sum(-1)
    entropy = entropy / math.log(logits.shape[-1])
    features = torch.cat([hidden.float(), embedding(candidate).float(),
                          confidence[..., None], entropy[..., None]], -1)
    return features.detach(), candidate


def correctness_labels(candidate, target, pad_id, eos_id):
    valid = (target != pad_id) & (target != eos_id)
    return (candidate == target).float(), valid


def gate_loss(logits, target, negative_cost=2.):
    # Penalize premature wrong WRITEs more than missed correct WRITEs.
    weights = torch.where(target.bool(), 1., negative_cost)
    return (F.binary_cross_entropy_with_logits(logits, target, reduction='none') * weights).mean()


def allow_write(candidate, eos_id, probability, threshold, is_final):
    return candidate != eos_id and (is_final or probability >= threshold)


def fingerprint(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def loader(args, split, limit=0, sampler=False):
    paths = dict(train=train_label_paths, dev=dev_label_paths, test=test_label_paths)
    dataset = StreamingPoseDataset(paths[split][args.dataset], args, split)
    collate = dataset.collate_fn
    if limit:
        dataset = Subset(dataset, range(min(limit, len(dataset))))
    sample = DistributedSampler(dataset, shuffle=True, seed=args.seed) if sampler else None
    return DataLoader(dataset, batch_size=1, shuffle=False, sampler=sample,
                      collate_fn=collate, num_workers=0), sample


@torch.no_grad()
def encoder_context(model, raw, endpoint, device):
    prefix = pose_prefix(raw, endpoint, device, torch.bfloat16)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        encoded = model.encode(prefix)
        context = decoder_inputs(model.mt5_model, encoded)
        if 'encoder_outputs' not in context:
            hidden = model.mt5_model.encoder(**context, return_dict=True).last_hidden_state
            context = dict(encoder_outputs=BaseModelOutput(last_hidden_state=hidden),
                           attention_mask=context['attention_mask'])
    return context


@torch.no_grad()
def decision_features(model, context, decoder_ids):
    with torch.autocast('cuda', dtype=torch.bfloat16):
        output = model.mt5_model(**context, decoder_input_ids=decoder_ids,
                                 output_hidden_states=True, use_cache=False, return_dict=True)
    return gate_features(output.decoder_hidden_states[-1], output.logits,
                         model.mt5_model.get_input_embeddings())


def reference_features(model, raw, text, endpoint, device):
    tokenizer = model.mt5_tokenizer
    target = tokenizer(text, return_tensors='pt')['input_ids'].to(device)
    decoder = model.mt5_model._shift_right(target)
    features, candidate = decision_features(model, encoder_context(model, raw, endpoint, device), decoder)
    labels, valid = correctness_labels(candidate, target, tokenizer.pad_token_id, tokenizer.eos_token_id)
    return features[valid], labels[valid]


def train(args, model, gate, device, rank, world, output):
    train_loader, sampler = loader(args, 'train', args.train_limit, world > 1)
    dev_loader, _ = loader(args, 'dev', args.dev_limit)
    network = DistributedDataParallel(gate, device_ids=[device.index]) if world > 1 else gate
    optimizer = torch.optim.AdamW(network.parameters(), lr=args.policy_lr, weight_decay=1e-4)
    best = float('inf')
    model_hash = fingerprint(args.finetune)
    for epoch in range(args.epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        network.train()
        totals = torch.zeros(3, device=device, dtype=torch.float64)
        for index, (raw, tgt) in enumerate(train_loader):
            # Arbitrary raw-frame endpoints, not a chunk lattice; never use future pose.
            total = int(raw['src_length_batch'][0])
            rng = random.Random(args.seed + epoch * 1000003 + index * world + rank)
            end = rng.randint(1, max(1, total - 1))
            features, labels = reference_features(model, raw, tgt['gt_sentence'][0], end, device)
            optimizer.zero_grad(set_to_none=True)
            scores = network(features)
            loss = gate_loss(scores, labels, args.negative_cost)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite policy loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            totals += torch.tensor([loss.item() * len(labels), labels.sum().item(), len(labels)], device=device)
            if rank == 0 and index % 100 == 0:
                print(f'epoch={epoch + 1}/{args.epochs} sample={index}/{len(train_loader)} '
                      f'loss={loss.item():.4f} positive={labels.mean().item():.3f}', flush=True)
        if world > 1:
            dist.all_reduce(totals)
        if rank == 0:
            gate.eval()
            stats = validate(args, model, gate, dev_loader, device)
            stats.update(epoch=epoch + 1, train_loss=(totals[0] / totals[2]).item(),
                         train_positive_fraction=(totals[1] / totals[2]).item())
            checkpoint = dict(gate=gate.state_dict(), optimizer=optimizer.state_dict(),
                              epoch=epoch + 1, args=vars(args), base_sha256=model_hash,
                              dev=stats, rng=torch.get_rng_state())
            torch.save(checkpoint, output / 'last_policy.pth')
            if stats['loss'] < best:
                best = stats['loss']
                torch.save(checkpoint, output / 'best_policy.pth')
            with (output / 'train.jsonl').open('a') as handle:
                handle.write(json.dumps(stats) + '\n')
            print(json.dumps(stats), flush=True)
        if world > 1:
            dist.barrier()


@torch.no_grad()
def validate(args, model, gate, data, device):
    features_all, labels_all = [], []
    for index, (raw, tgt) in enumerate(data):
        total = int(raw['src_length_batch'][0])
        end = random.Random(args.seed + index).randint(1, max(1, total - 1))
        features, labels = reference_features(model, raw, tgt['gt_sentence'][0], end, device)
        features_all.append(gate(features))
        labels_all.append(labels)
    scores, labels = torch.cat(features_all), torch.cat(labels_all)
    result = dict(loss=gate_loss(scores, labels, args.negative_cost).item(),
                  positive_fraction=labels.mean().item(), positions=len(labels))
    for threshold in [.5, .7, .9]:
        selected = scores.sigmoid() >= threshold
        correct = (selected & labels.bool()).sum().item()
        result[str(threshold)] = dict(write_fraction=selected.float().mean().item(),
                                     precision=correct / max(1, selected.sum().item()),
                                     recall=correct / max(1, labels.sum().item()))
    return result


@torch.no_grad()
def stream(args, model, gate, device, output):
    data, _ = loader(args, args.split, args.limit)
    records = []
    eos = model.mt5_tokenizer.eos_token_id
    start = model.mt5_model.config.decoder_start_token_id
    for index, (raw, tgt) in enumerate(data):
        length = int(raw['src_length_batch'][0])
        committed, steps = [], []
        for end in chunk_endpoints(length, args.read_stride):
            final = end == length
            torch.cuda.synchronize(device)
            begin = time.perf_counter()
            context = encoder_context(model, raw, end, device)
            decisions = []
            approved = list(committed)
            for _ in range(args.max_new_tokens):
                ids = torch.tensor([[start] + approved], device=device)
                features, candidates = decision_features(model, context, ids)
                candidate = int(candidates[0, -1])
                probability = gate(features[:, -1]).sigmoid().item()
                write = allow_write(candidate, eos, probability, args.write_threshold, final)
                decisions.append(dict(candidate=candidate, p_write=probability, write=write))
                if not write:
                    break
                approved.append(candidate)
            else:
                # Explicit guard, not silent truncation of an unbounded WRITE loop.
                raise RuntimeError('max_new_tokens reached without READ/EOS; inspect policy')
            committed = commit_tokens(approved, committed, args.mask_k, final)
            torch.cuda.synchronize(device)
            steps.append(dict(frames=end, visible_tokens=list(committed),
                              visible=decode_text(model.mt5_tokenizer, committed),
                              approved_tokens=approved, pending_tokens=approved[len(committed):],
                              decisions=decisions, compute_seconds=time.perf_counter() - begin))
        record = dict(name=raw['name_batch'][0], reference=tgt['gt_sentence'][0],
                      prediction=steps[-1]['visible'], frames=length, steps=steps,
                      al_ms=average_lagging([s['visible_tokens'] for s in steps],
                                           [s['frames'] for s in steps], args.fps))
        records.append(record)
        print(f'[{index + 1}/{len(data)}] {record["name"]}: {record["prediction"]}', flush=True)
    refs = [' '.join(list(r['reference'].replace('，', ',').replace('？', '?').replace(' ', ''))) for r in records]
    preds = [' '.join(list(r['prediction'].replace(' ', '').replace('\n', ''))) for r in records]
    bleu, rouge = translation_performance(refs, preds)
    summary = dict(**bleu, rouge=rouge, samples=len(records),
                   al_ms=sum(r['al_ms'] for r in records) / len(records), ne=0.,
                   character_al_ms=sum(average_lagging([list(s['visible']) for s in r['steps']],
                                                       [s['frames'] for s in r['steps']], args.fps)
                                       for r in records) / len(records),
                   first_text_ms=sum(next((s['frames'] / args.fps * 1000
                                            for s in r['steps'] if s['visible']),
                                           r['frames'] / args.fps * 1000)
                                     for r in records) / len(records),
                   nonfinal_text_fraction=sum(any(s['visible'] for s in r['steps'][:-1])
                                              for r in records) / len(records),
                   rtf=sum(s['compute_seconds'] for r in records for s in r['steps']) /
                   sum(r['frames'] / args.fps for r in records),
                   timing_note='No warmup; shared GPU; excludes file IO and pose extraction')
    (output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    with (output / 'samples.jsonl').open('w') as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + '\n')
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def main(args):
    if args.dataset != 'CSL_Daily' or args.rgb_support or args.future_mask_count:
        raise ValueError('First policy experiment supports CSL-Daily pose-only without future masks')
    if (not 0 <= args.write_threshold <= 1 or args.read_stride < 1 or args.epochs < 1
            or args.max_new_tokens < 1 or args.fps <= 0 or args.negative_cost <= 0 or args.mask_k < 0):
        raise ValueError('Invalid policy configuration')
    world = int(os.environ.get('WORLD_SIZE', '1'))
    rank = int(os.environ.get('RANK', '0'))
    device = torch.device('cuda', int(os.environ.get('LOCAL_RANK', '0')))
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group('nccl')
    output = Path(args.output_dir)
    if rank == 0:
        output.mkdir(parents=True, exist_ok=False)
        (output / 'args.json').write_text(json.dumps(vars(args), indent=2))
    if world > 1:
        dist.barrier()
    utils.set_seed(args.seed)
    model = Uni_Sign(args).to(device).eval().requires_grad_(False)
    checkpoint = torch.load(args.finetune, map_location='cpu')
    load_unisign_checkpoint(model, checkpoint['model'])
    del checkpoint
    gate = WriteGate(model.mt5_model.config.d_model).to(device)
    if args.mode == 'train':
        train(args, model, gate, device, rank, world, output)
    else:
        if world != 1:
            raise ValueError('Streaming policy evaluation is single GPU')
        checkpoint = torch.load(args.policy_checkpoint, map_location='cpu')
        if checkpoint['base_sha256'] != fingerprint(args.finetune):
            raise ValueError('Policy/base checkpoint mismatch')
        gate.load_state_dict(checkpoint['gate'], strict=True)
        gate.eval()
        stream(args, model, gate, device, output)
    if world > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(parents=[utils.get_args_parser()])
    parser.set_defaults(dataset='CSL_Daily', task='SLT', future_aware=True,
                        future_mask_count=0, max_length=100000, epochs=3, dtype='bf16')
    parser.add_argument('--mode', choices=['train', 'eval'], required=True)
    parser.add_argument('--policy-checkpoint', default='')
    parser.add_argument('--policy-lr', type=float, default=1e-4)
    parser.add_argument('--negative-cost', type=float, default=2.)
    parser.add_argument('--write-threshold', type=float, default=.7)
    parser.add_argument('--read-stride', type=int, default=1)
    parser.add_argument('--mask-k', type=int, default=0,
                        help='Withhold this many gate-approved tokens; reset pending text each new frame')
    parser.add_argument('--max-new-tokens', type=int, default=100)
    parser.add_argument('--fps', type=float, default=30.)
    parser.add_argument('--train-limit', type=int, default=0)
    parser.add_argument('--dev-limit', type=int, default=100)
    parser.add_argument('--limit', type=int, default=20)
    parser.add_argument('--split', choices=['dev', 'test'], default='dev')
    main(parser.parse_args())
