"""Evaluate Brier V2 MLP with the original streaming decoder."""
import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch

import utils
from adaptive_read_write import fingerprint
from brier_policy_v2 import BrierCorrelationPolicy, METHOD
from future_context import load_unisign_checkpoint
from models import Uni_Sign
from regret_readiness import evaluate
from script.audit_candidate_readiness import read_records, validate_record


def main(options):
    if not math.isfinite(options.threshold) or not 0 <= options.threshold <= 1 or options.limit < 0:
        raise ValueError('Expected a threshold in [0, 1] and a nonnegative sample limit')
    state = torch.load(options.policy, map_location='cpu')
    if state['method'] != METHOD or state['args'].get('policy_arch', 'mlp') != 'mlp':
        raise ValueError('This evaluator requires a Brier V2 MLP checkpoint')
    if state['base_sha256'] != fingerprint(options.base):
        raise ValueError('Policy and translator checkpoint fingerprints do not match')
    args = SimpleNamespace(**state['args'])
    args.finetune = str(options.base)
    args.policy_supervision = 'brier_gain_corr'
    args.policy_features = 'decoder'
    args.eval_split = 'test'
    args.threshold = options.threshold
    args.output_dir = str(options.output_dir)
    utils.set_seed(args.seed)
    device = torch.device('cuda', 0)
    model = Uni_Sign(args).to(device).eval().requires_grad_(False)
    base = torch.load(options.base, map_location='cpu')
    load_unisign_checkpoint(model, base['model'], initialize_future_mask=True)
    policy = BrierCorrelationPolicy(model.mt5_model.config.d_model).to(device)
    policy.load_state_dict(state['policy'], strict=True)
    summary = evaluate(model, policy, args, device, options.output_dir, options.limit)
    for record in read_records(options.output_dir / 'samples.jsonl'):
        validate_record(record, record, max_new_tokens=args.max_new_tokens)
    if summary['ne'] != 0 or summary['early_eos_samples'] or summary['truncated_samples']:
        raise RuntimeError('Evaluation contains revisions, early EOS, or truncated samples')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True, help='Matching prefix-adapted translator checkpoint')
    parser.add_argument('--policy', type=Path, required=True, help='Brier V2 MLP policy checkpoint')
    parser.add_argument('--threshold', type=float, default=.045)
    parser.add_argument('--output-dir', type=Path, required=True, help='New output directory')
    parser.add_argument('--limit', type=int, default=0, help='0 evaluates the entire test split')
    print(json.dumps(main(parser.parse_args())), flush=True)
