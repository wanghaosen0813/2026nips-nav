#!/usr/bin/env bash
set -eo pipefail

if [ "$#" -lt 7 ]; then
  echo "Usage: $0 DATASET MASTER_PORT OUTPUT_DIR SCENE_ID EPISODE_ID LABEL LOG_DIR" >&2
  exit 1
fi

DATASET="$1"
MASTER_PORT="$2"
OUTPUT_DIR="$3"
SCENE_ID="$4"
EPISODE_ID="$5"
LABEL="$6"
LOG_DIR="$7"

ROOT_DIR="/dev_vepfs/fly/zy/ApexNav"
EVAL_PY="/dev_vepfs/fly/zy/conda_envs/apexnav-ori-clean/bin/python"
ROS_SETUP="/dev_vepfs/fly/zy/conda_envs/ros-noetic311/setup.bash"
MASTER_URI="http://127.0.0.1:${MASTER_PORT}"
VLM_MODE="${VLM_MODE:-reuse}"
GDINO_PORT="${GDINO_PORT:-12181}"
BLIP2_PORT="${BLIP2_PORT:-12182}"
SAM_PORT="${SAM_PORT:-12183}"
YOLO_PORT="${YOLO_PORT:-12184}"
if [ "$VLM_MODE" = "reuse" ]; then
  START_GDINO="${START_GDINO:-0}"
  START_BLIP2="${START_BLIP2:-0}"
  START_SAM="${START_SAM:-0}"
  START_YOLO="${START_YOLO:-0}"
else
  START_GDINO="${START_GDINO:-1}"
  START_BLIP2="${START_BLIP2:-1}"
  START_SAM="${START_SAM:-1}"
  START_YOLO="${START_YOLO:-1}"
fi

mkdir -p "$OUTPUT_DIR" "$LOG_DIR"

cleanup() {
  jobs -pr | xargs -r kill >/dev/null 2>&1 || true
}
trap cleanup EXIT

wait_for_port() {
  local name="$1"
  local port="$2"
  local timeout_sec="${3:-60}"
  local deadline=$((SECONDS + timeout_sec))
  while [ "$SECONDS" -lt "$deadline" ]; do
    if python - "$port" <<'PY' >/dev/null 2>&1
import socket
import sys

port = int(sys.argv[1])
sock = socket.socket()
sock.settimeout(0.5)
try:
    sock.connect(("127.0.0.1", port))
finally:
    sock.close()
PY
    then
      return 0
    fi
    sleep 1
  done
  echo "[VLM] ${name} not reachable at 127.0.0.1:${port} after ${timeout_sec}s" >&2
  return 1
}

export CONDA_BUILD=
export NO_PROXY=127.0.0.1,localhost
export no_proxy=127.0.0.1,localhost
export HF_HOME=/dev_vepfs/fly/zy/hf_cache
export TRANSFORMERS_CACHE=/dev_vepfs/fly/zy/hf_cache/transformers
export HUGGINGFACE_HUB_CACHE=/dev_vepfs/fly/zy/hf_cache/hub
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="$ROOT_DIR:$ROOT_DIR/MobileSAM:$ROOT_DIR/GroundingDINO:$ROOT_DIR/devel_ros311/lib/python3.11/site-packages:$ROOT_DIR/ros_py39_shim"
export GROUNDING_DINO_PORT="$GDINO_PORT"
export BLIP2_ITM_PORT="$BLIP2_PORT"
export MOBILE_SAM_PORT="$SAM_PORT"
export YOLO_DETECTOR_PORT="$YOLO_PORT"

echo "[VLM] mode=${VLM_MODE} gdino=${GDINO_PORT} blip2=${BLIP2_PORT} sam=${SAM_PORT} yolo=${YOLO_PORT}"
echo "[VLM] start_flags gdino=${START_GDINO} blip2=${START_BLIP2} sam=${START_SAM} yolo=${START_YOLO}"

source /dev_vepfs/fly/miniconda3/etc/profile.d/conda.sh

conda activate /dev_vepfs/fly/zy/conda_envs/apexnav-ori-clean
if [ "$START_GDINO" = "1" ]; then
  "$EVAL_PY" -m vlm.detector.grounding_dino --port "$GDINO_PORT" > "$LOG_DIR/gdino.log" 2>&1 &
fi
if [ "$START_BLIP2" = "1" ]; then
  "$EVAL_PY" -m vlm.itm.blip2itm --port "$BLIP2_PORT" > "$LOG_DIR/blip2.log" 2>&1 &
fi
if [ "$START_SAM" = "1" ]; then
  "$EVAL_PY" -m vlm.segmentor.sam --port "$SAM_PORT" > "$LOG_DIR/sam.log" 2>&1 &
fi
if [ "$START_YOLO" = "1" ]; then
  "$EVAL_PY" -m vlm.detector.yolov7 --port "$YOLO_PORT" > "$LOG_DIR/yolov7.log" 2>&1 &
fi

wait_for_port "GroundingDINO" "$GDINO_PORT" 120
wait_for_port "BLIP2" "$BLIP2_PORT" 120
wait_for_port "SAM" "$SAM_PORT" 120
wait_for_port "YOLO" "$YOLO_PORT" 120

conda activate /dev_vepfs/fly/zy/conda_envs/ros-noetic311
ROS_MASTER_URI="$MASTER_URI" bash -lc "source \"$ROS_SETUP\" && roscore -p ${MASTER_PORT}" > "$LOG_DIR/roscore.log" 2>&1 &
sleep 8
ROS_MASTER_URI="$MASTER_URI" bash -lc "cd \"$ROOT_DIR\" && source \"$ROS_SETUP\" && source devel_ros311/setup.bash && roslaunch --wait exploration_manager exploration.launch" > "$LOG_DIR/planner.log" 2>&1 &
sleep 18

conda activate /dev_vepfs/fly/zy/conda_envs/apexnav-ori-clean
set +e
ROS_MASTER_URI="$MASTER_URI" timeout 900s "$EVAL_PY" -u "$ROOT_DIR/habitat_evaluation.py" \
  --dataset "$DATASET" \
  ++test_scene_id="$SCENE_ID" \
  ++test_episode_id="$EPISODE_ID" \
  ++test_object_label="$LABEL" \
  ++video_output_path="$OUTPUT_DIR" \
  need_video=false > "$LOG_DIR/eval.log" 2>&1
RC=$?
set -e

echo "RC=$RC"
if [ -f "$OUTPUT_DIR/episode_metrics.csv" ]; then
  echo "---episode_metrics.csv---"
  cat "$OUTPUT_DIR/episode_metrics.csv"
fi

exit "$RC"
