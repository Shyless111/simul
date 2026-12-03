import argparse
import json
import time
from copy import copy
from pathlib import Path

import torch
from torch.utils.data import DataLoader, SequentialSampler
from transformers import LogitsProcessor, LogitsProcessorList

from config import dev_label_paths, test_label_paths
from datasets import S2T_Dataset, StreamingPoseDataset, load_part_kp
from future_context import decoder_inputs, load_unisign_checkpoint
from models import Uni_Sign
from SLRT_metrics import translation_performance
from streaming_metrics import average_lagging, normalized_erasure, longest_common_prefix_length
import utils
from visual_adaptive import stability, adaptive_beta


class PreviousOutputBias(LogitsProcessor):
    """Interpolate model probabilities with the previous displayed output."""

    def __init__(self, previous_tokens, beta, decoder_prompt_length=1):
        self.previous_tokens = list(previous_tokens)
        self.beta = beta
        self.decoder_prompt_length = decoder_prompt_length

    def __call__(self, input_ids, scores):
        if self.beta == 0 or not self.previous_tokens:
            return scores

        generated = input_ids[:, self.decoder_prompt_length:]
        position = generated.shape[1]
        if position >= len(self.previous_tokens):
            return scores

        expected_prefix = torch.tensor(
            self.previous_tokens[:position],
            device=input_ids.device,
            dtype=input_ids.dtype,
        )
        if position == 0:
            matching_rows = torch.ones(
                input_ids.shape[0], device=input_ids.device, dtype=torch.bool
            )
        else:
            matching_rows = (generated == expected_prefix).all(dim=1)
        if not matching_rows.any():
            return scores

        probabilities = torch.softmax(scores[matching_rows].float(), dim=-1)
        probabilities.mul_(1.0 - self.beta)
        probabilities[:, self.previous_tokens[position]].add_(self.beta)
        scores[matching_rows] = probabilities.clamp_min(1e-30).log().to(scores.dtype)
        return scores


def content_token_ids(sequence, tokenizer):
    token_ids = sequence.tolist()
    removable_start = {tokenizer.pad_token_id, tokenizer.bos_token_id}
    removable_end = {tokenizer.pad_token_id, tokenizer.eos_token_id}
    while token_ids and token_ids[0] in removable_start:
        token_ids.pop(0)
    while token_ids and token_ids[-1] in removable_end:
        token_ids.pop()
    return token_ids


def pose_prefix(src_input, end_frame, device, dtype):
    total_frames = int(src_input['src_length_batch'][0])
    if not 0 < end_frame <= total_frames:
        raise ValueError('Streaming endpoint outside raw pose sequence')
    if 'raw_keypoints' in src_input:
        parts = load_part_kp(src_input['raw_keypoints'][:end_frame],
                             src_input['raw_scores'][:end_frame], force_ok=True)
        prefix = {key: value[None].to(device=device, dtype=dtype)
                  for key, value in parts.items()}
    else:
        prefix = {
            part: src_input[part][:, :end_frame].to(
                device=device, dtype=dtype, non_blocking=True
            )
            for part in ('body', 'left', 'right', 'face_all')
        }
    prefix['attention_mask'] = src_input['attention_mask'][:, :end_frame].to(
        device, non_blocking=True
    )
    prefix['src_length_batch'] = torch.tensor([end_frame], device=device)
    prefix['name_batch'] = src_input['name_batch']
    prefix['prefix_examples'] = torch.tensor([end_frame < total_frames], device=device)
    return prefix


def chunk_endpoints(frame_count, chunk_size):
    endpoints = list(range(chunk_size, frame_count, chunk_size))
    endpoints.append(frame_count)
    return endpoints


def decode_text(tokenizer, token_ids):
    return tokenizer.decode(token_ids, skip_special_tokens=True).replace('\n', '')


def commit_tokens(raw_tokens, previous_tokens, mask_k, is_final):
    """Withhold only new tokens; never retract an already committed prefix."""
    if raw_tokens[:len(previous_tokens)] != previous_tokens:
        raise ValueError('Decoder changed the committed token prefix')
    end = len(raw_tokens) if is_final else max(len(previous_tokens), len(raw_tokens) - mask_k)
    return raw_tokens[:end]


def agreement_commit(raw_tokens, previous_candidate, committed_tokens, is_final):
    """LocalAgreement-2 on candidate token IDs; committed text is never revised."""
    if raw_tokens[:len(committed_tokens)] != committed_tokens:
        raise ValueError('Decoder changed the committed token prefix')
    if is_final:
        return list(raw_tokens)
    if previous_candidate is None:
        return list(committed_tokens)
    if previous_candidate[:len(committed_tokens)] != committed_tokens:
        raise ValueError('Previous candidate does not contain the committed prefix')
    end = longest_common_prefix_length(previous_candidate, raw_tokens)
    return list(raw_tokens[:end])


def bounded_agreement_commit(raw_tokens, agreed_tokens, committed_tokens, max_pending, is_final):
    """Release agreed tokens or all but a bounded uncertain tail, whichever is longer."""
    bounded = commit_tokens(raw_tokens, committed_tokens, max_pending, is_final)
    return list(raw_tokens[:max(len(agreed_tokens), len(bounded))])


def text_agreement_commit(raw_tokens, previous_candidate, committed_tokens, is_final, tokenizer):
    """Allow equivalent text segmentations, but commit only current token boundaries."""
    agreed = agreement_commit(raw_tokens, previous_candidate, committed_tokens, is_final)
    if is_final or previous_candidate is None:
        return agreed
    old_text = decode_text(tokenizer, previous_candidate)
    new_text = decode_text(tokenizer, raw_tokens)
    common = new_text[:longest_common_prefix_length(old_text, new_text)]
    committed_text = decode_text(tokenizer, committed_tokens)
    baseline_length = len(decode_text(tokenizer, agreed))
    end = len(agreed)
    for length in range(end + 1, len(raw_tokens) + 1):
        prefix_text = decode_text(tokenizer, raw_tokens[:length])
        if (len(prefix_text) > baseline_length and common.startswith(prefix_text)
                and prefix_text.startswith(committed_text)):
            end = length
    return list(raw_tokens[:end])


def generate_append_only(model, encoded, committed_tokens, max_new_tokens, num_beams):
    start = model.mt5_model.config.decoder_start_token_id
    decoder_input_ids = torch.tensor(
        [[start] + list(committed_tokens)],
        dtype=torch.long, device=encoded['inputs_embeds'].device,
    )
    return model.mt5_model.generate(
        **decoder_inputs(model.mt5_model, encoded),
        decoder_input_ids=decoder_input_ids,
        max_new_tokens=max_new_tokens, num_beams=num_beams,
    )[0]


@torch.no_grad()
def evaluate_stream(args, model, data_loader):
    tokenizer = model.mt5_tokenizer
    device = next(model.parameters()).device
    mask_values = sorted(set(args.mask_k))
    local_agreement = getattr(args, 'local_agreement', False)
    records = {mask_k: [] for mask_k in mask_values}
    references = []

    autocast_dtype = torch.bfloat16 if args.dtype == 'bf16' else torch.float16
    for sample_index, (src_input, tgt_input) in enumerate(data_loader):
        if args.limit and sample_index >= args.limit:
            break

        frame_count = int(src_input['src_length_batch'][0])
        endpoints = chunk_endpoints(frame_count, args.chunk_size)
        histories = {mask_k: [] for mask_k in mask_values}
        previous = {mask_k: [] for mask_k in mask_values}
        previous_candidates = {mask_k: None for mask_k in mask_values}
        step_records = {mask_k: [] for mask_k in mask_values}
        previous_visual = None
        text_stability = {mask_k: 0.0 for mask_k in mask_values}
        last_endpoint = 0

        for end_frame in endpoints:
            if getattr(args, 'measure_rtf', False):
                torch.cuda.synchronize(device)
                step_start = time.perf_counter()
            prefix = pose_prefix(src_input, end_frame, device, autocast_dtype)
            with torch.autocast(device_type='cuda', dtype=autocast_dtype):
                encoded = model.encode(prefix)
                distance = 0.0
                if getattr(args, 'visual_adaptive', False):
                    # encode() puts prompt first; no future input slots are allowed here.
                    prompt_length = encoded['inputs_embeds'].shape[1] - end_frame
                    visual = encoded['inputs_embeds'][0, prompt_length + last_endpoint:
                                                     prompt_length + end_frame].float().mean(0)
                    if previous_visual is not None:
                        raw_distance = float(1 - torch.nn.functional.cosine_similarity(
                            visual, previous_visual, dim=0))
                        distance = max(0.0, min(1.0, (raw_distance - args.visual_min) /
                                               (args.visual_max - args.visual_min)))
                    else:
                        distance = 1.0  # No previous chunk: no evidence for preserving text.
                    previous_visual = visual.detach()
                last_endpoint = end_frame
                for mask_k in mask_values:
                    beta = (adaptive_beta(distance, text_stability[mask_k], args.beta_min,
                                          args.beta_max) if getattr(args, 'visual_adaptive', False)
                            else args.beta)
                    if args.append_only:
                        generated = generate_append_only(
                            model, encoded, previous[mask_k],
                            args.max_new_tokens, args.num_beams,
                        )
                    else:
                        processor = LogitsProcessorList([
                            PreviousOutputBias(previous[mask_k], beta)
                        ])
                        generated = model.generate(
                            encoded,
                            max_new_tokens=args.max_new_tokens,
                            num_beams=args.num_beams,
                            logits_processor=processor,
                        )[0]
                    raw_tokens = content_token_ids(generated, tokenizer)
                    visible_tokens = raw_tokens
                    if getattr(args, 'visual_adaptive', False):
                        old_candidate = previous_candidates[mask_k] or []
                        text_stability[mask_k] = stability(raw_tokens, old_candidate)
                    if local_agreement:
                        agreement_args = (raw_tokens, previous_candidates[mask_k],
                                          previous[mask_k], end_frame == frame_count)
                        if getattr(args, 'agreement_unit', 'token') == 'text':
                            visible_tokens = text_agreement_commit(*agreement_args, tokenizer)
                        else:
                            visible_tokens = agreement_commit(*agreement_args)
                        if args.agreement_max_pending is not None:
                            visible_tokens = bounded_agreement_commit(
                                raw_tokens, visible_tokens, previous[mask_k],
                                args.agreement_max_pending, end_frame == frame_count,
                            )
                    elif args.append_only:
                        visible_tokens = commit_tokens(
                            raw_tokens, previous[mask_k], mask_k, end_frame == frame_count,
                        )
                    elif end_frame < frame_count and mask_k:
                        visible_tokens = raw_tokens[:-mask_k]

                    previous[mask_k] = list(visible_tokens)
                    previous_candidates[mask_k] = list(raw_tokens)
                    histories[mask_k].append(list(visible_tokens))
                    step_records[mask_k].append({
                        'frames': end_frame,
                        'raw': decode_text(tokenizer, raw_tokens),
                        'raw_tokens': list(raw_tokens),
                        'visible': decode_text(tokenizer, visible_tokens),
                        'visible_tokens': list(visible_tokens),
                    })
                    if getattr(args, 'visual_adaptive', False):
                        step_records[mask_k][-1].update(beta=beta, visual_change=distance)
            if getattr(args, 'measure_rtf', False):
                torch.cuda.synchronize(device)
                step_records[mask_values[0]][-1]['compute_seconds'] = time.perf_counter() - step_start

        reference = tgt_input['gt_sentence'][0]
        references.append(reference)
        for mask_k in mask_values:
            final_text = decode_text(tokenizer, histories[mask_k][-1])
            records[mask_k].append({
                'name': src_input['name_batch'][0],
                'reference': reference,
                'prediction': final_text,
                'frames': frame_count,
                'al_ms': average_lagging(histories[mask_k], endpoints, args.fps),
                'ne': normalized_erasure(histories[mask_k]),
                'steps': step_records[mask_k],
            })
            if getattr(args, 'measure_rtf', False):
                record = records[mask_k][-1]
                record['video_seconds'] = frame_count / args.fps
                record['compute_seconds'] = sum(step['compute_seconds'] for step in record['steps'])
                record['rtf'] = record['compute_seconds'] / record['video_seconds']

        print(
            f'[{sample_index + 1}/{len(data_loader)}] '
            f'{src_input["name_batch"][0]}: {frame_count} frames, {len(endpoints)} chunks',
            flush=True,
        )

    summaries = {}
    for mask_k in mask_values:
        predictions = [record['prediction'] for record in records[mask_k]]
        metric_predictions = [
            ' '.join(list(text.replace(' ', '').replace('\n', '')))
            for text in predictions
        ]
        metric_references = [
            ' '.join(list(text.replace('，', ',').replace('？', '?').replace(' ', '')))
            for text in references
        ]
        bleu, rouge = translation_performance(metric_references, metric_predictions)
        summaries[mask_k] = {
            **bleu,
            'rouge': rouge,
            'al_ms': sum(item['al_ms'] for item in records[mask_k]) / len(records[mask_k]),
            'ne': sum(item['ne'] for item in records[mask_k]) / len(records[mask_k]),
            'samples': len(records[mask_k]),
        }
        if getattr(args, 'measure_rtf', False):
            items = records[mask_k]
            durations = torch.tensor([step['compute_seconds'] for item in items for step in item['steps']], dtype=torch.float64)
            video_seconds = sum(item['video_seconds'] for item in items)
            compute_seconds = sum(item['compute_seconds'] for item in items)
            summaries[mask_k]['timing'] = {
                'video_seconds': video_seconds,
                'compute_seconds': compute_seconds,
                'rtf': compute_seconds / video_seconds,
                'steps': len(durations),
                'step_mean_ms': durations.mean().item() * 1000,
                'step_p95_ms': torch.quantile(durations, 0.95).item() * 1000,
                'step_max_ms': durations.max().item() * 1000,
                'steps_over_chunk_budget': int((durations > args.chunk_size / args.fps).sum()),
            }

    return records, summaries


def main(args):
    if args.future_mask_count < 0:
        raise ValueError('future_mask_count must be non-negative')
    if (args.future_mask_count or args.disable_future_mask) and not args.future_aware:
        raise ValueError('Future input options require --future_aware')
    if args.future_aware and args.max_length != 100000:
        raise ValueError('Strict streaming uses raw frame timing: --max_length 100000')
    if args.dataset != 'CSL_Daily' or args.task != 'SLT' or args.rgb_support:
        raise ValueError('streaming_eval.py supports pose-only CSL-Daily SLT')
    if not 0 <= args.beta <= 1:
        raise ValueError('--beta must be in [0, 1]')
    if any(mask_k < 0 for mask_k in args.mask_k):
        raise ValueError('--mask-k values must be non-negative')
    if args.chunk_size <= 0 or args.fps <= 0:
        raise ValueError('--chunk_size and --fps must be positive')
    if args.limit < 0:
        raise ValueError('--limit must be non-negative')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for Uni-Sign streaming evaluation')
    if args.append_only and args.beta != 0:
        raise ValueError('--append-only requires --beta 0 (hard prefix replaces soft bias)')
    if args.visual_adaptive:
        if args.append_only or args.local_agreement or args.future_mask_count:
            raise ValueError('Visual adaptation requires re-translation without future slots')
        if not (0 <= args.visual_min < args.visual_max <= 2 and
                0 <= args.beta_min <= args.beta_max <= 1):
            raise ValueError('Invalid visual adaptation ranges')
    if args.local_agreement and (not args.append_only or set(args.mask_k) != {0}):
        raise ValueError('--local-agreement requires --append-only --mask-k 0; do not stack Mask-k')
    if args.agreement_unit != 'token' and not args.local_agreement:
        raise ValueError('--agreement-unit text requires --local-agreement')
    if args.agreement_max_pending is not None:
        if not args.local_agreement or args.agreement_max_pending < 0:
            raise ValueError('--agreement-max-pending requires local agreement and a non-negative value')
    if args.measure_rtf and len(set(args.mask_k)) != 1:
        raise ValueError('--measure-rtf requires exactly one --mask-k value')

    utils.set_seed(args.seed)
    label_paths = {'dev': dev_label_paths, 'test': test_label_paths}
    dataset_class = StreamingPoseDataset if args.future_aware or args.length_aware else S2T_Dataset
    dataset = dataset_class(label_paths[args.phase][args.dataset], args, args.phase)
    print('Preprocessing:', 'prefix-local raw pose (strict)' if args.future_aware or args.length_aware
          else 'legacy full-video normalization (not strictly causal)', flush=True)
    data_loader = DataLoader(
        dataset,
        batch_size=1,
        sampler=SequentialSampler(dataset),
        num_workers=args.num_workers,
        collate_fn=dataset.collate_fn,
        pin_memory=args.pin_mem,
    )

    model = Uni_Sign(args).cuda().eval()
    state_dict = torch.load(args.finetune, map_location='cpu')['model']
    load_unisign_checkpoint(model, state_dict, initialize_future_mask=args.future_mask_count == 0)

    if args.calibrate_visual:
        distances = []
        with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            for index, (src, _) in enumerate(data_loader):
                if args.limit and index >= args.limit:
                    break
                last, previous_visual = 0, None
                for end in chunk_endpoints(int(src['src_length_batch'][0]), args.chunk_size):
                    encoded = model.encode(pose_prefix(src, end, 'cuda', torch.bfloat16))
                    prompt = encoded['inputs_embeds'].shape[1] - end
                    visual = encoded['inputs_embeds'][0, prompt + last:prompt + end].float().mean(0)
                    if previous_visual is not None:
                        distances.append(float(1 - torch.nn.functional.cosine_similarity(
                            visual, previous_visual, dim=0)))
                    previous_visual, last = visual, end
        if not distances or args.phase != 'dev':
            raise ValueError('Calibration needs dev samples with multiple chunks')
        output = Path(args.output_dir)
        output.mkdir(parents=True, exist_ok=True)
        (output / 'visual_range.json').write_text(json.dumps(dict(
            minimum=min(distances), maximum=max(distances), pairs=len(distances),
            phase=args.phase, checkpoint=args.finetune, chunk_size=args.chunk_size), indent=2))
        return

    if args.measure_rtf:
        warmup_args = copy(args)
        warmup_args.limit = 1
        warmup_args.measure_rtf = False
        print('RTF warmup: one complete streaming sample (excluded from timing)', flush=True)
        evaluate_stream(warmup_args, model, data_loader)
    records, summaries = evaluate_stream(args, model, data_loader)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / 'eval_args.json').write_text(
        json.dumps(vars(args), ensure_ascii=False, indent=2), encoding='utf-8'
    )
    for mask_k, mask_records in records.items():
        output_path = output_dir / f'{args.phase}_stream_mask{mask_k}.jsonl'
        with output_path.open('w', encoding='utf-8') as handle:
            for record in mask_records:
                handle.write(json.dumps(record, ensure_ascii=False) + '\n')

    summary_path = output_dir / f'{args.phase}_stream_summary.json'
    serializable = {str(key): value for key, value in summaries.items()}
    summary_path.write_text(
        json.dumps(serializable, ensure_ascii=False, indent=2), encoding='utf-8'
    )
    print(json.dumps(serializable, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        'CSL-Daily streaming evaluation', parents=[utils.get_args_parser()]
    )
    parser.add_argument('--phase', choices=['dev', 'test'], default='test')
    parser.add_argument('--measure-rtf', action='store_true',
                        help='Synchronize CUDA and time prefix preprocessing through subtitle submission; warm up one sample')
    parser.add_argument('--beta', type=float, default=0.2)
    parser.add_argument('--visual-adaptive', action='store_true')
    parser.add_argument('--calibrate-visual', action='store_true')
    parser.add_argument('--visual-min', type=float, default=0.0)
    parser.add_argument('--visual-max', type=float, default=1.0)
    parser.add_argument('--beta-min', type=float, default=0.05)
    parser.add_argument('--beta-max', type=float, default=0.25)
    parser.add_argument('--mask-k', type=int, nargs='+', default=list(range(7)))
    parser.add_argument('--fps', type=float, default=30.0)
    parser.add_argument('--num-beams', type=int, default=4)
    parser.add_argument('--max-new-tokens', type=int, default=100)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--append-only', action='store_true',
                        help='Lock displayed tokens and only generate continuations; requires --beta 0')
    parser.add_argument('--local-agreement', action='store_true',
                        help='Commit only the common prefix of two consecutive candidates')
    parser.add_argument('--agreement-unit', choices=['token', 'text'], default='token',
                        help='Compare token IDs or decoded text; committed IDs are never retokenized')
    parser.add_argument('--agreement-max-pending', type=int, default=None,
                        help='Relax agreement: withhold at most this many candidate tokens, even if unconfirmed')
    main(parser.parse_args())
