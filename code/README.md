# BriG-SiSLT

**Is the Context Enough? Learning When to Emit in Simultaneous Sign Language Translation**

[🏠 **Project page** ↗](https://anonymous.4open.science/w/simul-C07E/index.html)　[▶️ **Streaming demos** ↗](https://anonymous.4open.science/w/simul-C07E/index.html#how2sign-demos)

## 🔎 Overview

**When is it safe to commit the next word?** In the opening example, the model waits after “the liquid is” and then emits *clear*. Once a word appears, it stays in the translation.

BriG-SiSLT learns this decision from **Brier gain**, the improvement in next-token prediction when the translator sees the full video. At inference, the policy uses only the current decoder state.

![Offline training, hybrid prefix adaptation and adaptive policy learning](../assets/paper/framework.png)

## ⏱️ Streaming inference

A higher threshold favors earlier output. The [policy](brig_sislt/training/brig.py) can emit multiple tokens from a single chunk without revising earlier text.

![Translation quality versus Average Lagging on CSL-Daily, PHOENIX2014T and How2Sign](../assets/paper/quality-latency.png)

## 🛠️ Getting started

Run from `code/` with Python 3.10 and a Uni-Sign pose checkpoint (`pose.pt`). All three datasets use mT5-base.

### Prepare How2Sign

Use the [converter](brig_sislt/data/prepare.py) with trusted Uni-Sign labels and pose files.

```bash
python -m pip install -r requirements.txt
python -m brig_sislt.data.prepare How2Sign train labels.train pose/train data/How2Sign --check-count
python -m brig_sislt.data.prepare How2Sign test labels.test pose/test data/How2Sign --check-count
```

### Train and evaluate

```bash
bash brig_sislt/scripts/train.sh How2Sign data/How2Sign/train.jsonl pose.pt
bash brig_sislt/scripts/evaluate.sh How2Sign data/How2Sign/test.jsonl pose.pt
```

The [evaluator](brig_sislt/evaluation/evaluate.py) saves BLEU-4, ROUGE-L and streaming latency under `runs/How2Sign/evaluation/test/`.

### Translate a single clip

For a 24 FPS video, pass the source frame rate to align timestamps with playback.

```bash
python -m brig_sislt.evaluation.infer How2Sign clip.npy --backbone pose.pt --alpha 0.05 --fps 24
```
