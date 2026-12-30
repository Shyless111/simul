"""Translate one pose sequence without a reference or dataset manifest."""
import argparse
from pathlib import Path

import torch

from ..training.brig import read_policy
from ..training.checkpoint import load
from ..data.data import read_video
from .evaluate import translate
from ..modeling.model import DATASETS, Translator


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=DATASETS)
    p.add_argument("pose", type=Path)
    p.add_argument("--backbone", type=Path, required=True)
    p.add_argument("--lm")
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--alpha", type=float, required=True)
    p.add_argument("--chunk", type=int, default=15)
    p.add_argument("--fps", type=float, help="Source frame rate for single-clip timestamps")
    args = p.parse_args()
    path = args.out / args.dataset
    model = Translator(args.dataset, args.backbone, args.lm)
    model.load_state_dict(load(path / "adapt.pt"))
    policy = read_policy(model.width)
    policy.load_state_dict(load(path / "policy.pt"))
    model.to(args.device).eval()
    policy.to(args.device).eval()
    video = read_video(args.pose, args.device)
    trace = translate(model, policy, video, args.dataset, args.alpha, args.chunk, args.fps)
    for i, t in enumerate(trace["times_s"], 1):
        text = model.tokenizer.decode(trace["tokens"][:i], skip_special_tokens=True)
        print(f"{t:.3f}s  {text}")


if __name__ == "__main__":
    main()
