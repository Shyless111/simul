#!/usr/bin/env bash
# CPU-only integration check using an intentionally overfit, two-example corpus.
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1
export PYTHONPATH=".:${PYTHONPATH:-}"
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
python tests/tiny_data.py "$work"
model=(--backbone "$work/pose.pt" --lm "$work/lm" --out "$work/runs" --device cpu)
data=(How2Sign "$work/tiny.jsonl" "${model[@]}")
python run.py offline "${data[@]}" --epochs 40 --lr 0.01
python run.py eval-offline "${data[@]}"
python run.py prefixes "${data[@]}"
python run.py adapt "${data[@]}" --epochs 1
python -m torch.distributed.run --standalone --nproc-per-node 2 run.py policy "${data[@]}" --epochs 1
python run.py eval "${data[@]}" --alpha 0.9 0.05 --chunk 2
python evaluate.py "$work/runs/How2Sign/evaluation/tiny/chunk2-alpha0.05.jsonl"
python infer.py How2Sign "$work/0.npy" "${model[@]}" --alpha 0.9 --chunk 2
