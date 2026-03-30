#!/usr/bin/env bash
set -eo pipefail

if [ "$#" -lt 3 ]; then
  echo "Usage: $0 CASE_CSV PORT_BASE OUTPUT_ROOT" >&2
  exit 1
fi

CASE_CSV="$1"
PORT_BASE="$2"
OUTPUT_ROOT="$3"

ROOT_DIR="/dev_vepfs/fly/zy/ApexNav"
RUN_SINGLE="$ROOT_DIR/scripts/run_single_exact_case.sh"
SUMMARY_CSV="$OUTPUT_ROOT/summary.csv"
LOG_ROOT="$OUTPUT_ROOT/logs"
VLM_MODE="${VLM_MODE:-reuse}"
GDINO_PORT="${GDINO_PORT:-12181}"
BLIP2_PORT="${BLIP2_PORT:-12182}"
SAM_PORT="${SAM_PORT:-12183}"
YOLO_PORT="${YOLO_PORT:-12184}"

mkdir -p "$OUTPUT_ROOT" "$LOG_ROOT"
echo 'dataset,scene_id,episode_id,label,reason,exit_code,result_text,success,count_steps,distance_to_goal,time_spend_sec,case_dir,log_dir' > "$SUMMARY_CSV"

export VLM_MODE
export GDINO_PORT
export BLIP2_PORT
export SAM_PORT
export YOLO_PORT

echo "[CURATED] vlm_mode=${VLM_MODE} gdino=${GDINO_PORT} blip2=${BLIP2_PORT} sam=${SAM_PORT} yolo=${YOLO_PORT}"

case_idx=0
tail -n +2 "$CASE_CSV" | while IFS=, read -r dataset scene_id episode_id label reason; do
  port=$((PORT_BASE + case_idx))
  safe_label="$(echo "$label" | tr ' /|' '___')"
  case_name="${dataset}_ep_${episode_id}_${safe_label}"
  case_dir="$OUTPUT_ROOT/$case_name"
  case_log_dir="$LOG_ROOT/$case_name"

  rm -rf "$case_dir" "$case_log_dir"
  mkdir -p "$case_dir" "$case_log_dir"

  set +e
  "$RUN_SINGLE" "$dataset" "$port" "$case_dir" "$scene_id" "$episode_id" "$label" "$case_log_dir"
  rc=$?
  set -e

  result_text="missing_result"
  success=""
  count_steps=""
  distance_to_goal=""
  time_spend_sec=""
  if [ -f "$case_dir/episode_metrics.csv" ]; then
    last_line="$(tail -n 1 "$case_dir/episode_metrics.csv")"
    IFS=',' read -r _scene _episode _label result_text success _spl _soft distance_to_goal _reward _pass _near count_steps _max time_spend_sec <<< "$last_line"
  fi

  echo "${dataset},${scene_id},${episode_id},${label},${reason},${rc},${result_text},${success},${count_steps},${distance_to_goal},${time_spend_sec},${case_dir},${case_log_dir}" >> "$SUMMARY_CSV"
  echo "[CURATED] dataset=${dataset} episode_id=${episode_id} label=${label} rc=${rc} result=${result_text} success=${success} steps=${count_steps} goal_dist=${distance_to_goal}"

  case_idx=$((case_idx + 1))
done

echo "[DONE] curated regression summary: $SUMMARY_CSV"
