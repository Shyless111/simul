"""Atomic writes and epoch-boundary recovery."""
import hashlib
from pathlib import Path

import torch


def fingerprint(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as src:
        for block in iter(lambda: src.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save(state, path):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def resume(args, target, optimizer):
    if not args.resume:
        return 0
    state = load(args.out / f"{args.stage}.resume.pt")
    if state["manifest"] != fingerprint(args.data):
        raise ValueError("The training manifest changed since the checkpoint")
    target.load_state_dict(state["weights"])
    optimizer.load_state_dict(state["optimizer"])
    return state["epoch"]
