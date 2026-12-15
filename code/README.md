# BriG-SiSLT

This is a compact reference implementation of the manuscript. It starts from precomputed keypoints and a pretrained Uni-Sign pose encoder. It does not include the original training infrastructure, data splits or trained checkpoints. The paper's scores have not been reproduced with this release.

| Component | Implementation |
| --- | --- |
| Frozen pose encoder and language model interface | `model.py`, `stgcn_layers/` |
| Brier gain, policy objective, stable prefixes, streaming and latency | `brig.py` |
| Stages I–III and evaluation | `run.py` |
| Synthetic CPU checks | `test_brig.py` |

## Setup

Use Python 3.10 and run from this directory.

```bash
python -m pip install -r requirements.txt
python -m pytest -q
```

Provide a trusted pose checkpoint containing the Uni-Sign pose-only weights, either directly or under `model`. Keys must match `PoseEncoder` including the projection, part embeddings and spatial and temporal ST-GCN blocks. Language weights load from the model identifier below or a local directory supplied with `--lm`.

| Dataset | Language model | FPS | α for low / high latency |
| --- | --- | ---: | --- |
| CSL-Daily | google/mt5-base | 30 | 0.90 / 0.04 |
| PHOENIX2014T | google/flan-t5-xl | 25 | 0.95 / 0.04 |
| How2Sign | google/mt5-base | 24 | 0.90 / 0.05 |

Prepare one UTF-8 JSONL manifest for each official split. Each line contains a pose path relative to the manifest and the reference translation. For example, a How2Sign entry could be

```json
{"pose":"poses/clip.npy","text":"You want to make sure that the liquid is clear and color free."}
```

Each NumPy file contains a single signer in COCO-WholeBody order, shape `[frames, 133, 3]`, with x, y and confidence at the original frame rate. Normalize only after slicing the observed frames. No future frame contributes to prefix normalization.

## Training and inference

Run each command in order for the same dataset and backbone. Substitute the appropriate manifests and thresholds from the table for other datasets.

```bash
python run.py offline How2Sign data/train.jsonl --backbone pose.pt
python run.py adapt   How2Sign data/train.jsonl --backbone pose.pt
python run.py policy  How2Sign data/train.jsonl --backbone pose.pt
python run.py eval    How2Sign data/test.jsonl  --backbone pose.pt --alpha 0.90 0.05
```

Checkpoints are saved in `runs/<dataset>/` after each epoch. Use a separate `--out` directory for each independent run. Defaults follow Section 6 and Appendix B with 20/10/10 epochs, AdamW, learning rate and weight decay both 0.0001, and an effective batch of 32. This single-device implementation accumulates translation gradients per example. The paper used four GPUs. FLAN-T5-XL requires substantial memory.

1. **Offline training** minimizes full-video cross-entropy. The pretrained visual extractor stays frozen in all stages. A learned projection adapts the 768-dimensional visual features to FLAN-T5-XL.
2. **Hybrid prefix adaptation** computes stable targets once with the frozen Stage I model before updating it. For every frame prefix, teacher forcing on the full greedy hypothesis gives the same matching tokens up to the first greedy disagreement. Equation 9 takes the running maximum of these lengths. This exact preprocessing can be expensive. A uniform random prefix then contributes proportional and stable targets with ρ = 0.5 and γ = 0.25. Empty targets contribute zero. Partial targets omit EOS.
3. **Policy learning** freezes the adapted translator and trains a 128-unit two-layer MLP on final decoder states. Full-vocabulary Brier gain is standardized over all valid positions in each batch. The loss includes the squared READ score with λ = 0.05.
4. **Streaming** follows Algorithm 1 with greedy next-token selection and 15-frame chunks. A score above α or premature EOS triggers another READ. Multiple tokens can be emitted without reading. Evaluation reports SacreBLEU-4, mean sentence ROUGE-L F1 and mean token Average Lagging in milliseconds. This implementation uses SacreBLEU zh tokenization for Chinese and 13a otherwise. Empty translations and missing EOS at the safety limit raise an error.

The synthetic tests exercise the training and checkpoint flow with a tiny T5 model and scripted output tokens. They do not measure translation quality.
