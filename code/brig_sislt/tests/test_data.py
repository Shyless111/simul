import gzip
import pickle

import numpy as np
import pytest

from ..data.data import check_split, manifest, read_video
from ..data.extract_pose import extract
from ..data.prepare import convert_pose, prepare


def test_unisign(tmp_path):
    labels = tmp_path / "labels.test"
    with gzip.open(labels, "wb") as f:
        pickle.dump({"key": {"video_path": "clip.mp4", "text": "示例"}}, f)
    pose = dict(keypoints=np.ones((6, 1, 133, 2)), scores=np.ones((6, 1, 133)),
                start=1, end=4)
    with (tmp_path / "clip.pkl").open("wb") as f:
        pickle.dump(pose, f)
    prepare(labels, tmp_path, tmp_path, "CSL-Daily", "test")
    row, = manifest(tmp_path / "test.jsonl")
    assert row["text"] == "示例" and row["frames"] == 3
    assert tuple(read_video(tmp_path / row["pose"]).shape) == (3, 133, 3)
    with pytest.raises(ValueError):
        convert_pose(dict(pose, end=9))


def test_split():
    check_split("How2Sign", "test", 2322)
    with pytest.raises(ValueError):
        check_split("How2Sign", "test", 2323)


def test_extraction():
    outputs = iter([(np.empty((0, 133, 2)), np.empty((0, 133))),
                    (np.ones((2, 133, 2)), np.array([[.1]*133, [.8]*133]))])
    pose = extract([np.zeros((10, 20, 3))]*2, lambda _: next(outputs))
    assert np.all(pose[0] == 0)
    assert pose[1, 0] == pytest.approx([.05, .1, .8])
