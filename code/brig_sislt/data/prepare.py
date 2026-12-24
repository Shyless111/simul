"""Convert trusted Uni-Sign labels and pose pickles to portable NumPy files."""
import argparse
import gzip
import json
import pickle
from pathlib import Path

import numpy as np

from .data import SPLITS, check_split


def convert_pose(record):
    xy, score = map(np.asarray, (record["keypoints"], record["scores"]))
    t = len(xy)
    if xy.shape == (t, 1, 133, 2):
        xy = xy[:, 0]
    if score.shape == (t, 1, 133):
        score = score[:, 0]
    if xy.shape != (t, 133, 2) or score.shape != (t, 133):
        raise ValueError("Expected one 133-joint signer per frame")
    start, end = record.get("start", 0), record.get("end", t)
    if not 0 <= start < end <= t:
        raise ValueError("Invalid start/end frame indices")
    pose = np.concatenate((xy, score[..., None]), -1)[start:end].astype(np.float32)
    if not np.isfinite(pose).all():
        raise ValueError("Non-finite coordinates or confidence")
    return pose


def prepare(labels, poses, output, dataset, split, strict=False):
    with gzip.open(labels, "rb") as f:
        rows = pickle.load(f)
    if strict:
        check_split(dataset, split, len(rows))
    dest = output / split
    dest.mkdir(parents=True, exist_ok=True)
    path = output / f"{split}.jsonl"
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf8") as f:
        for i, (key, row) in enumerate(rows.items()):
            source = poses / Path(row["video_path"]).with_suffix(".pkl")
            if not row["text"].strip():
                raise ValueError(f"Missing reference for {key}")
            with source.open("rb") as handle:
                pose = convert_pose(pickle.load(handle))
            target = dest / f"{i:06}.npy"
            np.save(target, pose, allow_pickle=False)
            item = dict(id=str(key), pose=target.relative_to(output).as_posix(),
                        text=row["text"], frames=len(pose))
            print(json.dumps(item, ensure_ascii=False), file=f)
    temp.replace(path)
    print(f"{dataset} {split}: {len(rows)} examples saved in {path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=SPLITS)
    p.add_argument("split", choices=["train", "dev", "test"])
    p.add_argument("labels", type=Path)
    p.add_argument("poses", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--check-count", dest="strict", action="store_true")
    prepare(**vars(p.parse_args()))
