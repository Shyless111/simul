"""Run the three stages of BriG-SiSLT or evaluate a saved model."""
import argparse
from pathlib import Path

import torch
import torch.distributed as dist

from .training.brig import read_policy
from .training.checkpoint import load
from .data.data import check_split, manifest
from .training.distributed import initialize, world
from .evaluation.evaluate import evaluate
from .modeling.model import DATASETS, Translator
from .training.prefixes import cache_targets
from .training.train import train


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["offline", "prefixes", "adapt", "policy", "eval", "eval-offline"])
    p.add_argument("dataset", choices=DATASETS)
    p.add_argument("data", type=Path, help="JSONL manifest")
    p.add_argument("--backbone", required=True, type=Path)
    p.add_argument("--lm", help="Local language model and tokenizer")
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch", type=int, default=32, help="Global batch size")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--alpha", type=float, nargs="+")
    p.add_argument("--chunk", type=int, default=15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--check-split", choices=["train", "dev", "test"])
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.stage == "eval" and not args.alpha:
        p.error("provide one or more --alpha thresholds")
    if args.batch < 1 or args.chunk < 1 or (args.epochs is not None and args.epochs < 1):
        p.error("batch, chunk and epochs must be positive")
    return args


def execute(args):
    rows = manifest(args.data)
    if args.check_split:
        check_split(args.dataset, args.check_split, len(rows))
    if args.stage.startswith("eval") and world() > 1:
        raise ValueError("Run evaluation on one process")
    torch.manual_seed(args.seed)
    args.out = args.out / args.dataset
    args.out.mkdir(parents=True, exist_ok=True)
    model = Translator(args.dataset, args.backbone, args.lm)
    if args.stage != "offline":
        name = "adapt" if args.stage in ("policy", "eval") else "offline"
        model.load_state_dict(load(args.out / f"{name}.pt"))
    policy = read_policy(model.width).to(args.device)
    model.to(args.device)
    if args.stage.startswith("eval"):
        if args.stage == "eval":
            policy.load_state_dict(load(args.out / "policy.pt"))
        evaluate(args, model, policy, rows)
        return
    stable = {}
    if args.stage in ("prefixes", "adapt"):
        stable = cache_targets(args, model, rows)
        if args.stage == "prefixes":
            return
    train(args, model, policy, rows, stable)


def main():
    args = arguments()
    args.device = initialize(args.device)
    try:
        execute(args)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
