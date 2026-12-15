"""Extract a single signer's 133 keypoints from an MP4 or ordered PNG frames."""
import argparse
from pathlib import Path

import numpy as np


def frames(source):
    import cv2
    if source.is_dir():
        for path in sorted(source.glob("*.png")):
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(f"Cannot read {path}")
            yield image
    else:
        reader = cv2.VideoCapture(str(source))
        try:
            while True:
                ok, image = reader.read()
                if not ok:
                    break
                yield image
        finally:
            reader.release()


def extract(images, estimator):
    poses = []
    for frame in images:
        xy, score = estimator(frame)
        if len(xy) == 0:
            poses.append(np.zeros((133, 3), dtype=np.float32))
            continue
        person = score.mean(axis=-1).argmax()
        coords = xy[person] / np.array(frame.shape[1::-1])
        poses.append(np.column_stack((coords, score[person])))
    if not poses:
        raise ValueError("No readable frames")
    return np.stack(poses).astype(np.float32)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    from rtmlib import Wholebody
    estimator = Wholebody(mode="lightweight", backend="onnxruntime", device=args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, extract(frames(args.source), estimator), allow_pickle=False)
