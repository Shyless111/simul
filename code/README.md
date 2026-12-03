# Brier V2: streaming sign language translation code

Anonymous source release for the Brier-gain-supervised READ/WRITE policy. This directory contains the actual policy training implementation, shared translator and streaming decoder dependencies, evaluation metrics, and regression tests.

| File | Purpose |
| --- | --- |
| `brier_policy_v2.py` | Signed-gain normalization, correlation objective, policy batching, training and threshold sweeps |
| `regret_readiness.py` | Full-vocabulary Brier gain, decoder-state features, prefix sampling and READ/WRITE decisions |
| `evaluate_brier.py` | Evaluate a saved V2 MLP policy with its matching translator |
| `models.py`, `datasets.py` | Uni-Sign translator and pose/label loading |
| `streaming_metrics.py`, `SLRT_metrics.py` | Latency, revision and translation metrics |
| `tests/` | Numerical, gradient, checkpoint and streaming-decision checks |
| `source_manifest.json` | Exported source hashes and distribution changes |

Shared research modules retain their existing experimental classes and orchestration helpers. The method presented on the project page is **Brier V2 + MLP**, not the Transformer, cross-attention, REINA or auxiliary-risk variants also present in the source.

## Environment

Checked with Python 3.10.22, PyTorch 2.1.1 + CUDA 12.1, and Transformers 4.40.0. `requirements.txt` records the installed versions used for release checks; a fresh dependency installation has not been verified. Run the commands below from this `code/` directory after extracting the anonymous repository ZIP:

```bash
python -m pip install -r requirements.txt
python -m pytest -q tests
python brier_policy_v2.py --help
python evaluate_brier.py --help
```

## Data and checkpoint prerequisites

This source release does **not** contain datasets, language-model files, translator weights, trained policy weights or private experiment traces. The exact prefix-adapted translator used for the reported measurements is not distributed here; source alone cannot reproduce those scores.

Prepare CSL-Daily labels and pose sequences in the format consumed by `datasets.StreamingPoseDataset`. Edit relative paths in `config.py` as needed:

```text
code/
  data/CSL_Daily/labels.train
  data/CSL_Daily/labels.dev
  data/CSL_Daily/labels.test
  dataset/CSL_Daily/pose_format/
  pretrained_weight/mt5-base/
```

The translator checkpoint must contain a `model` state dictionary and match the Uni-Sign architecture. Brier policy training assumes an already prefix-adapted translator. Training that translator is a separate stage; an unadapted checkpoint does not reproduce the reported setting.

The backbone follows [Uni-Sign](https://github.com/ZechengLi19/Uni-Sign). Third-party attribution is retained. This release does not change upstream licenses or ownership.

## Training

Set `BASE` to a compatible prefix-adapted translator. First generate the fixed test-reference trace used by the original trainer's audit:

```bash
BASE=/absolute/path/to/prefix_adapted_translator.pth
CUDA_VISIBLE_DEVICES=0 python regret_readiness.py \
  --mode eval --control-wait1 --finetune "$BASE" \
  --output_dir out/csl_daily_candidate_regret_read10_20261114/full_wait1_control \
  --read-stride 10 --fps 30 --test-limit 0
```

Then run the original training entry point:

```bash
CUDA_VISIBLE_DEVICES=0 python brier_policy_v2.py \
  --gpu 0 --finetune "$BASE" --policy-arch mlp \
  --policy-batch-size 16 --epochs 5 --lr 0.0001 \
  --lambda-reg 0.05 --bn-epsilon 0.00001 \
  --output_dir out/brier_v2
```

The original launcher waits for at least 45,000 MiB free GPU memory. It evaluates all 1,176 test videos at each threshold after every epoch. Output directories must be new. `--smoke` uses a small subset and two policy epochs, but still needs real data and weights.

Checkpoints are saved to `out/brier_v2/policy/epochN_policy.pth`. The 98,561-parameter policy uses detached prefix decoder states, signed full-vocabulary Brier gains, valid-token batch standardization, and `-mean(q*z) + 0.05*mean(q*q)`. Only policy weights are optimized.

The original experiment used test curves for exploratory selection. For confirmatory evaluation, lock choices without using the final test split. This limitation is disclosed on the project page.

## Evaluation

The evaluator verifies the translator's SHA-256 fingerprint against the policy checkpoint:

```bash
CUDA_VISIBLE_DEVICES=0 python evaluate_brier.py \
  --base "$BASE" \
  --policy out/brier_v2/policy/epoch4_policy.pth \
  --threshold 0.045 --output-dir out/brier_eval_alpha0045
```

Add `--limit 2` for a two-video check. The original streaming decoder uses the sigmoid READ score directly: READ if `q > threshold`, otherwise commit a greedy token; nonfinal EOS forces READ, and the final video prefix bypasses the policy. Results include traces, BLEU-4, token/character average lagging, normalized erasure, early EOS and truncation counts.

## Verification limits

Release checks cover CPU numerical tests and mocked streaming examples. Full GPU training and dataset evaluation are not rerun for publication. Data and checkpoints remain separate prerequisites.
