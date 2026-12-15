# Is the Context Enough? Learning When to Emit in Simultaneous Sign Language Translation

**BriG-SiSLT** learns when to wait for more signing and when to emit a token. The READ policy uses the current decoder state. During training, Brier gain measures how much the complete video improves the prediction of the reference token.

## Code

[Setup and training instructions](code/README.md) · [Requirements](code/requirements.txt)

| Source | Contents |
| --- | --- |
| [brig.py](code/brig.py) | Brier gain, policy loss and READ/WRITE decisions |
| [model.py](code/model.py) | Pose encoder and translation model |
| [run.py](code/run.py) | Training and evaluation |
| [test_brig.py](code/test_brig.py) | CPU tests |

## Demos

- [Project page](https://anonymous.4open.science/w/simul-C07E/index.html)
- [Streaming examples](https://anonymous.4open.science/w/simul-C07E/index.html#demos)
- [Interactive system replay](https://anonymous.4open.science/w/simul-C07E/index.html#system-demo)

The page reproduces Table 1 and Figure 3 from the manuscript. The examples replay recorded outputs in the browser. No camera access or inference service is required.

The pose encoder follows Uni-Sign (Li et al., 2025) and ST-GCN (Yan et al., 2018). Video credits and licenses appear with the examples. Dataset files, model weights and training logs are excluded.
