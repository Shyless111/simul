#!/usr/bin/env bash
set -euo pipefail
dataset=${1:?Provide dataset, test manifest and pose checkpoint}
manifest=${2:?Missing test manifest}
weights=${3:?Missing pose checkpoint}
shift 3
case "$dataset" in
  CSL-Daily)    thresholds=(0.90 0.04) ;;
  PHOENIX2014T) thresholds=(0.95 0.04) ;;
  How2Sign)     thresholds=(0.90 0.05) ;;
  *) echo "Unknown dataset" >&2; exit 2 ;;
esac
common=("$dataset" "$manifest" --backbone "$weights" --check-split test)
python -m brig_sislt.cli eval-offline "${common[@]}" "$@"
python -m brig_sislt.cli eval "${common[@]}" --chunk 15 --alpha "${thresholds[@]}" "$@"
