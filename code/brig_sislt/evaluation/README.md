# Evaluation

`evaluate.py` runs the translator on a user-supplied manifest and writes one JSONL emission trace plus one JSON summary per operating point. It reports BLEU-4, ROUGE-L, and Average Lagging for streaming runs. `infer.py` prints the incremental output for one pose sequence.

```bash
python -m brig_sislt.cli eval DATASET data/test.jsonl --backbone pose.pt --alpha 0.90 0.05 --chunk 15
python -m brig_sislt.evaluation.evaluate runs/DATASET/evaluation/test/chunk15-alpha0.05.jsonl
python -m brig_sislt.evaluation.infer DATASET clip.npy --backbone pose.pt --alpha 0.05
```

Evaluation consumes predictions from the released model. It does not run a hidden model, fill missing references, or report paper numbers by itself.
