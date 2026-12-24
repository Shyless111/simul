#!/usr/bin/env bash
set -euo pipefail
dataset=${1:?Provide dataset, training manifest and pose checkpoint}
manifest=${2:?Missing training manifest}
weights=${3:?Missing pose checkpoint}
shift 3
launcher=(python)
if (( ${NPROC_PER_NODE:-1} > 1 )); then
  launcher=(python -m torch.distributed.run --standalone --nproc-per-node "$NPROC_PER_NODE")
fi
for stage in offline prefixes adapt policy; do
  "${launcher[@]}" -m brig_sislt.cli "$stage" "$dataset" "$manifest" --backbone "$weights" "$@"
done
