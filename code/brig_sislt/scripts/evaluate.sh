#!/usr/bin/env bash
set -euo pipefail
dataset="${1:-How2Sign}"
datasets="data/${dataset}"
manifest="${2:-${datasets}/test.jsonl}"
weights="${3:-pose.pt}"

case "$dataset" in
  CSL-Daily)    thresholds=(0.90 0.04) ;;
  PHOENIX2014T) thresholds=(0.95 0.04) ;;
  How2Sign)     thresholds=(0.90 0.05) ;;
  *) echo "Unknown dataset" >&2; exit 2 ;;
esac
common=("$dataset" "$manifest" --backbone "$weights" --check-split test)
python -m brig_sislt.cli eval-offline "${common[@]}" "${@:4}"
python -m brig_sislt.cli eval "${common[@]}" --chunk 15 --alpha "${thresholds[@]}" "${@:4}"
