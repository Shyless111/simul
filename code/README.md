# BriG-SiSLT code

This directory contains the public implementation described in the manuscript. It is arranged like the Uni-Sign release, with separate data, modeling, training, evaluation, and test components.

## Installation

Use Python 3.10 with the versions in `requirements.txt`.

```bash
python -m pip install -r requirements.txt
```

Pose extraction has optional dependencies.

```bash
python -m pip install -r requirements-pose.txt
```

Run commands from this `code/` directory with the repository root on `PYTHONPATH`.

## Components

- [Data](brig_sislt/data/README.md) converts trusted Uni-Sign label and pose files into portable manifests.
- [Modeling](brig_sislt/modeling/README.md) contains the pose-only Uni-Sign encoder and language-model interface.
- [Training](brig_sislt/training/README.md) implements the three stages and checkpoint recovery.
- [Evaluation](brig_sislt/evaluation/README.md) scores saved predictions and records streaming emissions.
- [Tests](brig_sislt/tests/README.md) checks code contracts. It does not claim to reproduce the paper's benchmark scores.

## Entry points

```bash
python -m brig_sislt.cli offline DATASET MANIFEST --backbone POSE_CHECKPOINT
python -m brig_sislt.cli prefixes DATASET MANIFEST --backbone POSE_CHECKPOINT
python -m brig_sislt.cli adapt DATASET MANIFEST --backbone POSE_CHECKPOINT
python -m brig_sislt.cli policy DATASET MANIFEST --backbone POSE_CHECKPOINT
python -m brig_sislt.cli eval DATASET TEST_MANIFEST --backbone POSE_CHECKPOINT --alpha 0.90 0.05
```

The commands load the local assets supplied by the user. They do not download or embed data, checkpoints, or model outputs.

## Reproducibility boundary

The evaluation command computes BLEU-4, ROUGE-L, and Average Lagging from the predictions it produces. It writes JSONL emission traces and JSON summaries. No reported paper number is hard-coded into the evaluator, and no generated result is presented as a reproduced benchmark unless the user runs the command on the official split and matching checkpoint.
