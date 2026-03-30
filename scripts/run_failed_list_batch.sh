#!/usr/bin/env bash
set -eo pipefail

if [ "$#" -lt 6 ]; then
  echo "Usage: $0 DATASET MASTER_PORT CUDA_DEVICE OUTPUT_ROOT SUMMARY_CSV INDEX_FILE [MAX_CASES]" >&2
  exit 1
fi

DATASET="$1"
MASTER_PORT="$2"
CUDA_DEVICE="$3"
OUTPUT_ROOT="$4"
SUMMARY_CSV="$5"
INDEX_FILE="$6"
MAX_CASES="${7:-}"

mapfile -t EPISODES < <(grep -E '^[0-9]+$' "$INDEX_FILE")
if [ -n "$MAX_CASES" ]; then
  EPISODES=("${EPISODES[@]:0:$MAX_CASES}")
fi

"$(dirname "$0")/run_random_debug_batch.sh" "$DATASET" "$MASTER_PORT" "$CUDA_DEVICE" "$OUTPUT_ROOT" "$SUMMARY_CSV" "${EPISODES[@]}"
