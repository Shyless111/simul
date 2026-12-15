# BriG-SiSLT

This implementation covers pose extraction, offline translation, hybrid prefix adaptation, adaptive READ/WRITE policy learning, streaming inference and evaluation. Dataset files and pretrained weights must be obtained separately. The published benchmark scores have not been independently reproduced with this implementation.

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

## Preparing data

### Uni-Sign annotations and pose files

Use the official train, dev and test partitions. The converter reads trusted gzip-compressed label pickles and corresponding pose pickles. Never unpickle files from an untrusted source. Each label maps a sample ID to `video_path` and `text`. The converter replaces an MP4 suffix with `.pkl`, reads `keypoints` and `scores`, and respects any half-open `[start, end)` sentence boundaries.

```bash
python prepare.py CSL-Daily train labels.train pose_format data/CSL-Daily --check-count
python prepare.py PHOENIX2014T test labels.test pose/test data/PHOENIX2014T --check-count
python prepare.py How2Sign test labels.test test-pose-rtmpose-192 data/How2Sign --check-count
```

Repeat for the other splits. Each invocation creates a split manifest and one NumPy array per clip. Use separate output directories for different datasets. A matching count does not verify that sample identities match the paper.

### Raw video

For a single-signer MP4 or a folder of sequentially named PNG frames, install the optional pose dependencies. RTMLib fetches its detector and pose weights on first use. The extractor selects the highest mean confidence detection per frame and keeps missing frames as zeros. This lightweight extraction path may differ from the precomputed benchmark poses.

```bash
python -m pip install -r requirements-pose.txt
python extract_pose.py ../assets/demos/how2sign/case-1.mp4 clip.npy
```

### Custom manifests

Prepare one UTF-8 JSONL manifest for each official split. Each line contains a pose path relative to the manifest and the reference translation. For example, a How2Sign entry could be

```json
{"pose":"poses/clip.npy","text":"You want to make sure that the liquid is clear and color free."}
```

Each NumPy file contains a single signer in COCO-WholeBody order, shape `[frames, 133, 3]`, with x, y and confidence at the original frame rate. Normalize only after slicing the observed frames. No future frame contributes to prefix normalization.

## Training and inference

Run each command in order for the same dataset and backbone. Substitute the appropriate manifests and thresholds from the table for other datasets.

```bash
python run.py offline How2Sign data/How2Sign/train.jsonl --backbone pose.pt
python run.py prefixes How2Sign data/How2Sign/train.jsonl --backbone pose.pt
python run.py adapt   How2Sign data/How2Sign/train.jsonl --backbone pose.pt
python run.py policy  How2Sign data/How2Sign/train.jsonl --backbone pose.pt
python run.py eval-offline How2Sign data/How2Sign/test.jsonl --backbone pose.pt
python run.py eval    How2Sign data/How2Sign/test.jsonl  --backbone pose.pt --alpha 0.90 0.05
```

Checkpoints are saved in `runs/<dataset>/` after each epoch. Use a separate `--out` directory for each independent run. Defaults follow Section 6 and Appendix B with 20/10/10 epochs, AdamW, learning rate and weight decay both 0.0001, and an effective batch of 32. Translation gradients are accumulated per example. When launched with torchrun, workers synchronize gradients and compute gain statistics over all valid target positions across workers. The paper used four GPUs. FLAN-T5-XL requires substantial memory.

1. **Offline training** minimizes full-video cross-entropy. The pretrained visual extractor stays frozen in all stages. A learned projection adapts the 768-dimensional visual features to FLAN-T5-XL.
2. **Hybrid prefix adaptation** computes stable targets once with the frozen Stage I model before updating it. For every frame prefix, teacher forcing on the full greedy hypothesis gives the same matching tokens up to the first greedy disagreement. Equation 9 takes the running maximum of these lengths. This exact preprocessing can be expensive. A uniform random prefix then contributes proportional and stable targets with ρ = 0.5 and γ = 0.25. Empty targets contribute zero. Partial targets omit EOS.
3. **Policy learning** freezes the adapted translator and trains a 128-unit two-layer MLP on final decoder states. Full-vocabulary Brier gain is standardized over all valid positions in each batch. The loss includes the squared READ score with λ = 0.05.
4. **Streaming** follows Algorithm 1 with greedy next-token selection and 15-frame chunks. A score above α or premature EOS triggers another READ. Multiple tokens can be emitted without reading. Evaluation reports SacreBLEU-4, mean sentence ROUGE-L F1 and mean token Average Lagging in milliseconds. This implementation uses SacreBLEU zh tokenization for Chinese and 13a otherwise. Empty translations and missing EOS at the safety limit raise an error.

## Running experiments

The scripts below run all stages and evaluate the two Table 1 thresholds for the selected dataset. The evaluation script checks the test count before scoring. Omit `NPROC_PER_NODE` for a single process. Use the same language model, backbone, tokenizer and output directory throughout a run.

```bash
NPROC_PER_NODE=4 bash scripts/train.sh How2Sign data/How2Sign/train.jsonl pose.pt --check-split train
bash scripts/evaluate.sh How2Sign data/How2Sign/test.jsonl pose.pt
```

The `prefixes` command caches the frozen teacher's targets by checkpoint and pose content. The adaptation stage also generates missing entries. Computing the teacher at every frame may take substantial time. Checkpoints include standalone weights and a separate recovery file for each stage. To continue an interrupted stage, set the desired total epoch count and keep the original training manifest and worker count.

```bash
python run.py policy How2Sign data/How2Sign/train.jsonl --backbone pose.pt --epochs 10 --resume
```

## Using a trained model

```bash
python infer.py How2Sign clip.npy --backbone pose.pt --alpha 0.05
python evaluate.py runs/How2Sign/evaluation/test/chunk15-alpha0.05.jsonl
```

Single-clip inference prints the accumulated translation at each emission. Evaluation writes a JSON summary and a JSONL trace per operating point under `runs/<dataset>/evaluation/<manifest stem>/`. Each record stores sample ID, reference, prediction, token IDs, source frame count, emission frames and timestamps. Rescoring reads these traces without rerunning the translator. Offline evaluation uses the Stage I model and reports no streaming AL.

## Verification

To check the CLI end to end without fetching data or weights, run the following from the code directory.

```bash
bash scripts/smoke.sh
```

The script generates two synthetic clips, fits a tiny T5 model to the same sentence, trains the policy on two CPU processes, evaluates both thresholds and prints incremental translations. It uses temporary files and deletes them on exit. Its scores are only a software check.

The synthetic unit tests exercise the training and checkpoint flow with a tiny T5 model and scripted output tokens. They do not measure translation quality.
