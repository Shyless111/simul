# Is the Context Enough? Learning When to Emit in Simultaneous Sign Language Translation

**BriG-SiSLT** learns when to wait for more signing and when to emit a token. The READ policy uses the current decoder state. During training, Brier gain measures how much the complete video improves the prediction of the reference token.

## Code

[Installation and data formats](code/README.md) · [Training](code/scripts/train.sh) · [Evaluation](code/scripts/evaluate.sh) · [Self-contained CPU example](code/scripts/smoke.sh)

| Workflow | Source |
| --- | --- |
| Video and pose preparation | [Pose extraction](code/extract_pose.py) · [Uni-Sign conversion](code/prepare.py) · [Dataset checks](code/data.py) |
| Translator | [Model](code/model.py) · [ST-GCN](code/stgcn_layers/stgcn_block.py) · [Skeleton graphs](code/stgcn_layers/gcn_utils.py) |
| Offline and hybrid training | [Training loop](code/train.py) · [Stable teacher targets](code/prefixes.py) |
| Adaptive policy | [Brier gain and READ/WRITE decisions](code/brig.py) |
| Experiment management | [CLI](code/run.py) · [Distributed training](code/distributed.py) · [Checkpoint recovery](code/checkpoint.py) |
| Translation and scoring | [Single-clip inference](code/infer.py) · [Evaluation and rescoring](code/evaluate.py) |
| Verification | [Training pipeline](code/tests/test_brig.py) · [Data](code/tests/test_data.py) · [Distributed updates](code/tests/test_distributed.py) |

## Demos

- [Project page](https://anonymous.4open.science/w/simul-C07E/index.html)
- [Streaming examples](https://anonymous.4open.science/w/simul-C07E/index.html#demos)
- [Interactive system replay](https://anonymous.4open.science/w/simul-C07E/index.html#system-demo)

The page reproduces Table 1 and Figure 3 from the manuscript. The examples replay recorded outputs in the browser. No camera access or inference service is required.

The pose encoder follows Uni-Sign (Li et al., 2025) and ST-GCN (Yan et al., 2018). Video credits and licenses appear with the examples. Dataset files, model weights and training logs are excluded.
