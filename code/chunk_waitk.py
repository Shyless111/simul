"""Prefix-recomputed chunk-counted wait-k for pose-only Uni-Sign."""

import argparse
import contextlib
import datetime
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
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler, Subset
from transformers.modeling_outputs import BaseModelOutput

import utils
from config import train_label_paths, dev_label_paths, test_label_paths
from datasets import StreamingPoseDataset
from future_context import decoder_inputs
from models import Uni_Sign
from streaming_eval import pose_prefix, chunk_endpoints, decode_text
from streaming_metrics import average_lagging, normalized_erasure
from SLRT_metrics import translation_performance
from path_waitk import full_path_loss, pack_decoder_context


def source_endpoint(total_frames, token_index, wait_k, chunk_size=10):
    """Zero-based target position j reads min(T, (k+j)*chunk_size) frames."""
    if total_frames < 1 or token_index < 0 or wait_k < 1 or chunk_size < 1:
        raise ValueError('Invalid wait-k schedule')
    return min(total_frames, (wait_k + token_index) * chunk_size)


def write_budget(chunks_read, tokens_written, wait_k):
    if chunks_read < 0 or tokens_written < 0 or wait_k < 1:
        raise ValueError('Invalid wait-k state')
    return max(0, chunks_read - wait_k + 1 - tokens_written)


def scheduled_example(raw, target, position, wait_k, chunk_size, start_id, device):
    end = source_endpoint(int(raw['src_length_batch'][0]), position, wait_k, chunk_size)
    src = pose_prefix(raw, end, device, torch.bfloat16)
    # No proportional character labels: the sampled reference token is supervised
    # exactly where the wait-k path permits it, with only earlier reference tokens.
    history = torch.cat([target.new_tensor([[start_id]]), target[:, :position]], dim=1)
    return src, dict(decoder_ids=history, next_token=target[:, position]), end


class ChunkWaitK(Uni_Sign):
    def forward(self, src_input, target):
        if 'path_labels' in target:
            return full_path_loss(self, src_input, target['path_labels'], target['endpoints'])
        encoded = self.encode(src_input)
        result = self.mt5_model(**decoder_inputs(self.mt5_model, encoded),
                                decoder_input_ids=target['decoder_ids'], use_cache=False,
                                return_dict=True)
        return F.cross_entropy(result.logits[:, -1].float(), target['next_token'],
                               label_smoothing=self.args.label_smoothing)


def data_loader(args, split, limit=0, distributed=False):
    paths = dict(train=train_label_paths, dev=dev_label_paths, test=test_label_paths)
    data = StreamingPoseDataset(paths[split][args.dataset], args, split)
    collate = data.collate_fn
    if limit:
        data = Subset(data, range(min(limit, len(data))))
    sampler = DistributedSampler(data, shuffle=True, seed=args.seed) if distributed else None
    return DataLoader(data, batch_size=1, sampler=sampler, collate_fn=collate, num_workers=0), sampler


@torch.no_grad()
def greedy_token(model, context, committed, path_history=None):
    start = model.mt5_model.config.decoder_start_token_id
    ids = torch.tensor([[start] + committed], device=context['attention_mask'].device)
    if path_history is not None:
        context = pack_decoder_context(path_history + [context])
    result = model.mt5_model(**context, decoder_input_ids=ids,
                            use_cache=False, return_dict=True)
    return int(result.logits[0, -1].argmax())


@torch.no_grad()
def evaluate(args, model, data, device, output=None, label='dev'):
    model.eval()
    records = []
    eos = model.mt5_tokenizer.eos_token_id
    for index, (raw, target) in enumerate(data):
        total = int(raw['src_length_batch'][0])
        endpoints = chunk_endpoints(total, args.chunk_size)
        committed, steps, path_history = [], [], []
        finished, ended_at = False, None
        for chunk_index, end in enumerate(endpoints, 1):
            final = end == total
            budget = (args.max_new_tokens if final else write_budget(chunk_index, len(committed), args.wait_k))
            emitted = []
            torch.cuda.synchronize(device)
            begin = time.perf_counter()
            if budget and not finished:
                src = pose_prefix(raw, end, device, torch.bfloat16)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    encoded = model.encode(src)
                    # At EOF all remaining targets share one Encoder context.
                    context = decoder_inputs(model.mt5_model, encoded)
                    if 'encoder_outputs' not in context:
                        hidden = model.mt5_model.encoder(**context, return_dict=True).last_hidden_state
                        context = dict(encoder_outputs=BaseModelOutput(last_hidden_state=hidden),
                                       attention_mask=context['attention_mask'])
                    for _ in range(budget):
                        token = greedy_token(model, context, committed,
                                             path_history if args.full_path else None)
                        if token == eos:
                            if final or not args.continue_after_eos:
                                finished, ended_at = True, end
                            break
                        committed.append(token)
                        if args.full_path:
                            path_history.append(context)
                        emitted.append(token)
                    if final and not finished:
                        raise RuntimeError('Final decoding reached max_new_tokens without EOS')
            torch.cuda.synchronize(device)
            steps.append(dict(frames=end, chunk=chunk_index, budget=budget,
                              new_tokens=emitted, visible_tokens=list(committed),
                              visible=decode_text(model.mt5_tokenizer, committed),
                              eos=finished, compute_seconds=time.perf_counter() - begin))
        histories = [step['visible_tokens'] for step in steps]
        record = dict(name=raw['name_batch'][0], reference=target['gt_sentence'][0],
                      prediction=steps[-1]['visible'], frames=total, steps=steps,
                      eos_frame=ended_at,
                      al_ms=average_lagging(histories, endpoints, args.fps),
                      character_al_ms=average_lagging([list(s['visible']) for s in steps], endpoints, args.fps),
                      ne=normalized_erasure(histories))
        records.append(record)
        if index % 20 == 0 or index + 1 == len(data):
            print(f'[{index + 1}/{len(data)}] wait={args.wait_k} {record["name"]}: {record["prediction"]}', flush=True)
    refs = [' '.join(list(r['reference'].replace('，', ',').replace('？', '?').replace(' ', ''))) for r in records]
    preds = [' '.join(list(r['prediction'].replace(' ', '').replace('\n', ''))) for r in records]
    bleu, rouge = translation_performance(refs, preds)
    seconds = sum(s['compute_seconds'] for r in records for s in r['steps'])
    stats = dict(**bleu, rouge=rouge, samples=len(records), wait_k=args.wait_k, chunk_size=args.chunk_size,
                 continue_after_eos=args.continue_after_eos,
                 al_ms=sum(r['al_ms'] for r in records) / len(records),
                 character_al_ms=sum(r['character_al_ms'] for r in records) / len(records),
                 ne=sum(r['ne'] for r in records) / len(records),
                 first_text_ms=sum(next((s['frames'] / args.fps * 1000 for s in r['steps'] if s['visible']),
                                       r['frames'] / args.fps * 1000) for r in records) / len(records),
                 early_eos_samples=sum(r['eos_frame'] < r['frames'] for r in records),
                 rtf=seconds / sum(r['frames'] / args.fps for r in records),
                 timing_note='Synchronized; no warmup; excludes file IO/pose extraction; check GPU load')
    if output is not None:
        (output / f'{label}_summary.json').write_text(json.dumps(stats, indent=2, ensure_ascii=False))
        with (output / f'{label}_samples.jsonl').open('w') as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + '\n')
    return stats


def atomic_save(state, path):
    temp = path.with_suffix('.tmp')
    torch.save(state, temp)
    os.replace(temp, path)


def train(args, model, device, rank, world, output):
    data, sampler = data_loader(args, 'train', args.train_limit, world > 1)
    model.mt5_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    if world > 1:
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
        network = DistributedDataParallel(model, device_ids=[device.index], find_unused_parameters=True)
    else:
        network = model
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4, foreach=False)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, args.epochs * math.ceil(len(data) / args.gradient_accumulation_steps))
    start, best = 0, -1.
    if args.resume:
        state = torch.load(args.resume, map_location='cpu')
        old = state['args']
        for key in ['epochs', 'chunk_size', 'train_wait_k', 'gradient_accumulation_steps',
                    'train_limit', 'seed', 'world_size', 'wait_k', 'dev_limit', 'lr']:
            if old[key] != getattr(args, key):
                raise ValueError(f'Resume configuration changed: {key}')
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        start, best = state['epoch'] + 1, state['best_bleu4']
    for epoch in range(start, args.epochs):
        utils.set_seed(args.seed + epoch * world + rank)
        if sampler is not None:
            sampler.set_epoch(epoch)
        network.train()
        optimizer.zero_grad(set_to_none=True)
        totals = torch.zeros(5, device=device, dtype=torch.float64)
        for index, (raw, target_text) in enumerate(data):
            rng = random.Random(args.seed + epoch * 1000003 + index * world + rank)
            wait_k = (rng.randint(1, math.ceil(int(raw['src_length_batch'][0])/args.chunk_size))
                      if args.full_path else rng.choice(args.train_wait_k))
            target = model.mt5_tokenizer(target_text['gt_sentence'][0], return_tensors='pt')['input_ids'].to(device)
            if args.full_path:
                endpoints = [source_endpoint(int(raw['src_length_batch'][0]), j, wait_k,
                                             args.chunk_size) for j in range(target.shape[1])]
                src, target_input = raw, dict(path_labels=target, endpoints=endpoints)
                end, position = sum(endpoints)/len(endpoints), (target.shape[1]-1)/2
            else:
                position = rng.randrange(target.shape[1])
                src, target_input, end = scheduled_example(raw, target, position, wait_k, args.chunk_size,
                                                           model.mt5_model.config.decoder_start_token_id, device)
            last_micro = ((index + 1) % args.gradient_accumulation_steps == 0 or index + 1 == len(data))
            denom = min(args.gradient_accumulation_steps,
                        len(data) - (index // args.gradient_accumulation_steps) * args.gradient_accumulation_steps)
            sync = contextlib.nullcontext() if last_micro or world == 1 else network.no_sync()
            with sync:
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    loss = network(src, target_input)
                if not torch.isfinite(loss):
                    raise RuntimeError('Non-finite chunk wait-k loss')
                (loss / denom).backward()
            if args.full_path and index == 0:
                gradient_groups = {}
                for name in ['proj_linear', 'pose_proj', 'mt5_model.encoder', 'mt5_model.decoder']:
                    gradients = [p.grad for n,p in model.named_parameters()
                                 if n.startswith(name) and p.grad is not None]
                    gradient_groups[name] = any(bool(g.abs().sum()>0) for g in gradients)
                if not all(gradient_groups.values()):
                    raise RuntimeError(f'Full-path gradient check failed: {gradient_groups}')
                if rank == 0:
                    (output/f'epoch{epoch+1}_path_audit.json').write_text(json.dumps(dict(
                        name=raw['name_batch'][0], wait_k=wait_k,
                        original_frames=int(raw['src_length_batch'][0]),
                        target_tokens=target.tolist(), source_endpoints=endpoints,
                        gradient_groups=gradient_groups), indent=2))
            if last_micro:
                nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
            totals += torch.tensor([loss.item(), end, position, end == int(raw['src_length_batch'][0]), 1], device=device)
            if rank == 0 and index % 100 == 0:
                print(f'epoch={epoch + 1}/{args.epochs} sample={index}/{len(data)} '
                      f'wait={wait_k} target_index={position} visible={end} loss={loss.item():.4f}', flush=True)
        if world > 1:
            dist.all_reduce(totals)
        if rank == 0:
            dev, _ = data_loader(args, args.selection_split, args.dev_limit)
            stats = evaluate(args, model, dev, device, output, args.selection_split + '_latest')
            improved = stats['bleu4'] > best
            best = max(best, stats['bleu4'])
            atomic_save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                             epoch=epoch, best_bleu4=best, args=vars(args)), output / 'last_checkpoint.pth')
            if improved:
                atomic_save(dict(model=model.state_dict(), epoch=epoch, args=vars(args)), output / 'best_checkpoint.pth')
            if args.full_path:
                atomic_save(dict(model=model.state_dict(), epoch=epoch, args=vars(args)),
                            output / f'epoch{epoch+1}_checkpoint.pth')
            stats.update(epoch=epoch + 1, train_loss=(totals[0] / totals[4]).item(),
                         mean_visible_frames=(totals[1] / totals[4]).item(),
                         mean_target_position=(totals[2] / totals[4]).item(),
                         full_source_fraction=(totals[3] / totals[4]).item())
            with (output / 'log.jsonl').open('a') as handle:
                handle.write(json.dumps(stats) + '\n')
            print(json.dumps(stats), flush=True)
        if world > 1:
            dist.barrier()


def main(args):
    if (args.dataset != 'CSL_Daily' or args.rgb_support or args.future_mask_count or args.distill_weight
            or args.batch_size != 1 or args.max_length != 100000 or args.freeze_decoder):
        raise ValueError('Chunk wait-k experiment requires all-frame pose-only, no masks/distillation, microbatch 1')
    if (args.wait_k < 1 or any(k < 1 for k in args.train_wait_k) or not args.train_wait_k
            or args.chunk_size < 1 or args.fps <= 0 or args.max_new_tokens < 1
            or args.epochs < 1 or args.gradient_accumulation_steps < 1 or not args.output_dir):
        raise ValueError('Invalid wait-k experiment configuration')
    if args.mode == 'train' and args.future_aware:
        raise ValueError('Training uses the original offline architecture without unused future mask parameter')
    rank, world = int(os.environ.get('RANK', '0')), int(os.environ.get('WORLD_SIZE', '1'))
    device = torch.device('cuda', int(os.environ.get('LOCAL_RANK', '0')))
    args.world_size, args.rank, args.local_rank = world, rank, device.index
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group('nccl', timeout=datetime.timedelta(hours=2))
    output = Path(args.output_dir)
    if rank == 0:
        output.mkdir(parents=True, exist_ok=bool(args.resume))
        (output / ('resume_args.json' if args.resume else 'args.json')).write_text(json.dumps(vars(args), indent=2))
    if world > 1:
        dist.barrier()
    utils.set_seed(args.seed)
    model = ChunkWaitK(args).to(device)
    state = torch.load(args.resume or args.finetune, map_location='cpu')
    model.load_state_dict(state['model'], strict=True)
    del state
    if args.mode == 'train':
        train(args, model, device, rank, world, output)
    else:
        if world != 1:
            raise ValueError('Wait-k decoding evaluation uses one GPU')
        data, _ = data_loader(args, args.split, args.limit)
        print(json.dumps(evaluate(args, model, data, device, output, args.split)), flush=True)
    if world > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(parents=[utils.get_args_parser()])
    parser.set_defaults(dataset='CSL_Daily', task='SLT', future_aware=False, future_mask_count=0,
                        max_length=100000, batch_size=1, chunk_size=10, epochs=20,
                        gradient_accumulation_steps=8, lr=1e-4)
    parser.add_argument('--mode', choices=['train', 'eval'], required=True)
    parser.add_argument('--train-wait-k', nargs='+', type=int, default=[1, 3, 5])
    parser.add_argument('--wait-k', type=int, default=3)
    parser.add_argument('--resume', default='')
    parser.add_argument('--train-limit', type=int, default=0)
    parser.add_argument('--dev-limit', type=int, default=100)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--split', choices=['dev', 'test'], default='test')
    parser.add_argument('--fps', type=float, default=30.)
    parser.add_argument('--max-new-tokens', type=int, default=100)
    parser.add_argument('--full-path', action='store_true')
    parser.add_argument('--continue-after-eos', action='store_true',
                        help='Nonfinal EOS ends the round, not the video; final EOS still terminates decoding')
    parser.add_argument('--selection-split', choices=['dev', 'test'], default='dev')
    main(parser.parse_args())
