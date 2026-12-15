"""Input validation and split accounting for single-signer pose sequences."""
import json
from pathlib import Path

import numpy as np
import torch

# Train / development / test counts from Section 6.1.
SPLITS = {
    "CSL-Daily": (18401, 1077, 1176),
    "PHOENIX2014T": (7096, 519, 642),
    "How2Sign": (31128, 1741, 2322),
}


def check_split(dataset, split, count):
    expected = SPLITS[dataset][("train", "dev", "test").index(split)]
    if count != expected:
        raise ValueError(f"{dataset} {split}: expected {expected} records, found {count}. "
                         "Check the source split and clip boundaries before benchmarking.")


def manifest(path):
    rows, seen = [], set()
    for number, line in enumerate(Path(path).read_text(encoding="utf8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        key = row.get("id", row["pose"])
        if not key or key in seen or not row["text"].strip():
            raise ValueError(f"Missing text or invalid/duplicate ID on line {number}")
        seen.add(key)
        rows.append(dict(row, id=key))
    if not rows:
        raise ValueError("Empty manifest")
    return rows


def read_video(path, device="cpu"):
    pose = np.load(path, allow_pickle=False)
    if pose.ndim != 3 or pose.shape[1:] != (133, 3) or not len(pose) or not np.isfinite(pose).all():
        raise ValueError(f"{path}: expected finite [frames, 133, 3] keypoints")
    return torch.as_tensor(pose, device=device, dtype=torch.float32)
