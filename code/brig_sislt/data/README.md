# Data

`prepare.py` converts trusted Uni-Sign label and pose-pickle files into one NumPy pose file and one JSONL record per example. `extract_pose.py` extracts COCO-WholeBody poses from user-provided videos when the optional RTMLib dependencies are installed.

```bash
python -m brig_sislt.data.prepare How2Sign test labels.test pose/test data/How2Sign --check-count
python -m brig_sislt.data.extract_pose clip.mp4 clip.npy
```

The converter validates shape, finite values, sentence boundaries, and official split counts. Source videos and labels are not included in this repository.
