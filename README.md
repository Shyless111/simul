# BriG-SiSLT

## Is the Context Enough? Learning When to Emit in Simultaneous Sign Language Translation

BriG-SiSLT learns when to read another sign-language video chunk and when to emit the next token. The policy is supervised by Brier gain, which measures whether additional visual context improves the next-token prediction.

## News

- The anonymous project page includes streaming translation examples, Figure 1, the method overview, and the reported main-results table.
- The public repository contains the pose-only Uni-Sign front end, the three training stages, streaming inference, and the evaluation pipeline described in the paper.

## Overview

The release follows the paper's three stages.

1. Offline translation training on complete videos.
2. Hybrid prefix adaptation with direct and stable-prefix supervision.
3. Adaptive READ/WRITE policy learning from full-vocabulary Brier gain.

The public implementation is intended for researchers who already have the dataset files, pose checkpoints, and language-model weights. These assets are not redistributed here.

## Project page

[Anonymous project page](https://anonymous.4open.science/w/simul-C07E/index.html)

## Code

The code is organized by responsibility.

| Component | Contents |
| --- | --- |
| [Data](code/brig_sislt/data/README.md) | Pose extraction, label conversion, split checks, and manifest loading |
| [Modeling](code/brig_sislt/modeling/README.md) | Uni-Sign pose encoder, ST-GCN layers, and the T5 translator |
| [Training](code/brig_sislt/training/README.md) | Offline training, prefix adaptation, Brier policy learning, checkpoints, and distributed updates |
| [Evaluation](code/brig_sislt/evaluation/README.md) | Offline/streaming metrics, emission traces, and single-clip inference |
| [Tests](code/brig_sislt/tests/README.md) | Code-level unit tests and a synthetic smoke check |

The main CLI is `code/brig_sislt/cli.py`. The shell entry points are under `code/brig_sislt/scripts/`.

## Data and checkpoints

Obtain CSL-Daily, PHOENIX2014T, or How2Sign from their original providers and follow their licenses. Prepare pose sequences with the converter in [code/brig_sislt/data/prepare.py](code/brig_sislt/data/prepare.py). A manifest points to one `[frames, 133, 3]` NumPy pose file and its reference translation per line.

The translator uses the pose-only Uni-Sign checkpoint and the language-model weights selected in [model.py](code/brig_sislt/modeling/model.py). The repository does not contain benchmark checkpoints, private experiment traces, or dataset videos.

## TODO

See [TODO.md](TODO.md). Items are limited to release work that is still genuinely outstanding. No unpublished scores or placeholder evaluation scripts are listed as completed work.

## Citation

Citation metadata will be added after the anonymous submission metadata is finalized.
