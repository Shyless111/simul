#!/usr/bin/env bash
set -euo pipefail
dataset="${1:-How2Sign}"
datasets="data/${dataset}"
manifest="${2:-${datasets}/train.jsonl}"
weights="${3:-pose.pt}"

launcher=(python)
if (( ${NPROC_PER_NODE:-1} > 1 )); then
  launcher=(python -m torch.distributed.run --standalone --nproc-per-node "$NPROC_PER_NODE")
fi
for stage in offline prefixes adapt policy; do
  "${launcher[@]}" -m brig_sislt.cli "$stage" "$dataset" "$manifest" --backbone "$weights" "${@:4}"
done
