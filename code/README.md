# BriG-SiSLT

**Is the Context Enough? Learning When to Emit in Simultaneous Sign Language Translation**

[Project page](https://anonymous.4open.science/w/simul-C07E/index.html) · [Streaming demos](https://anonymous.4open.science/w/simul-C07E/index.html#how2sign-demos) · [Training script](brig_sislt/scripts/train.sh) · [Evaluation script](brig_sislt/scripts/evaluate.sh)

## Overview

After translating “So you need to,” should the model emit *find* now or wait for the next sign? A premature word cannot be revised, and waiting costs time. **BriG-SiSLT** learns when additional frames are likely to improve the next prediction.

During training, we compare the translator’s predictions given the observed frames and the full video. The reduction in Brier score measures the benefit of seeing the remaining frames. At inference, a small policy estimates that benefit from the current decoder state alone.

![BriG-SiSLT training framework showing offline translation, hybrid prefix adaptation and adaptive policy learning](../assets/paper/framework.png)

| Stage | What the model learns |
| --- | --- |
| I · [Offline translation](brig_sislt/modeling/model.py) | Translate a complete sign video using a frozen pose encoder and a T5 language model. |
| II · [Hybrid prefix adaptation](brig_sislt/training/prefixes.py) | Translate partial videos using both length-proportional targets and prefixes that agree with the offline teacher’s full translation. |
| III · [Adaptive policy learning](brig_sislt/training/brig.py) | Freeze the adapted translator and train a two-layer MLP to predict when to **READ** another chunk or **WRITE** a token. |

## Streaming inference

The policy reads another 15-frame chunk when its READ score exceeds the threshold α. Otherwise, the translator can emit several tokens from the same frames. Raising α favors earlier output. The same checkpoint supports different latency settings.

![BLEU versus Average Lagging on CSL-Daily, PHOENIX2014T and How2Sign](../assets/paper/quality-latency.png)

*Figure 3 from the paper. Each point on the BriG-SiSLT curve uses a different decision threshold. Higher BLEU and lower Average Lagging are preferable.*

## Getting started

Run the commands from `code/` with Python 3.10. Supply a Uni-Sign pose-only checkpoint as `pose.pt`. The translator loads the language model listed below unless you pass a local directory with `--lm`.

| Dataset | Language model | FPS | α for low / high latency |
| --- | --- | ---: | --- |
| CSL-Daily | mT5-base | 30 | 0.90 / 0.04 |
| PHOENIX2014T | FLAN-T5-XL | 25 | 0.95 / 0.04 |
| How2Sign | mT5-base | 24 | 0.90 / 0.05 |

### Prepare the data

The [converter](brig_sislt/data/prepare.py) reads trusted Uni-Sign label and pose pickles. It writes one NumPy array per clip and a JSONL manifest containing the pose path and reference translation. The examples below use How2Sign.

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

The [training loop](brig_sislt/training/train.py) saves checkpoints under `runs/How2Sign/`. The [evaluator](brig_sislt/evaluation/evaluate.py) writes predictions, emission times and metric summaries under `runs/How2Sign/evaluation/test/`. It reports BLEU-4 and ROUGE-L for both modes, plus token Average Lagging in milliseconds for streaming.

### Translate one clip

Use the adapted translator and policy checkpoints with a pose array of shape `[frames, 133, 3]`. The [inference script](brig_sislt/evaluation/infer.py) prints the translation as each token appears.

```bash
python -m brig_sislt.evaluation.infer How2Sign clip.npy --backbone pose.pt --alpha 0.05
```

## TODO

- [x] Publish the project page and interactive streaming examples.
- [x] Release the pose processing, training, inference and evaluation code.
- [ ] Verify the sample IDs for each benchmark split.
- [ ] Release trained checkpoints and the corresponding evaluation traces.
