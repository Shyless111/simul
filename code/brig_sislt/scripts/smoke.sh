#!/usr/bin/env bash
# CPU-only integration check using an intentionally overfit, two-example corpus.
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1
export PYTHONPATH=".:${PYTHONPATH:-}"
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
python -m brig_sislt.tests.tiny_data "$work"
model=(--backbone "$work/pose.pt" --lm "$work/lm" --out "$work/runs" --device cpu)
data=(How2Sign "$work/tiny.jsonl" "${model[@]}")
python -m brig_sislt.cli offline "${data[@]}" --epochs 40 --lr 0.01
python -m brig_sislt.cli eval-offline "${data[@]}"
python -m brig_sislt.cli prefixes "${data[@]}"
python -m brig_sislt.cli adapt "${data[@]}" --epochs 1
python -m torch.distributed.run --standalone --nproc-per-node 2 -m brig_sislt.cli policy "${data[@]}" --epochs 1
python -m brig_sislt.cli eval "${data[@]}" --alpha 0.9 0.05 --chunk 2
python -m brig_sislt.evaluation.evaluate "$work/runs/How2Sign/evaluation/tiny/chunk2-alpha0.05.jsonl"
python -m brig_sislt.evaluation.infer How2Sign "$work/0.npy" "${model[@]}" --alpha 0.9 --chunk 2
