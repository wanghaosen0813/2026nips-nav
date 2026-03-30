#!/usr/bin/env bash
set -eo pipefail

DATASET="$1"
MASTER_PORT="$2"
CUDA_DEVICE="$3"
OUTPUT_ROOT="$4"
SUMMARY_CSV="$5"
shift 5
EPISODE_IDS=("$@")

ROOT_DIR="/dev_vepfs/fly/zy/ApexNav"
PYTHON_BIN="/dev_vepfs/fly/zy/conda_envs/apexnav-ori-clean/bin/python"
ROS_ENV_PREFIX="${ROS_ENV_PREFIX:-/dev_vepfs/fly/zy/conda_envs/ros-noetic311}"
CATKIN_DEVEL_DIR="${CATKIN_DEVEL_DIR:-devel_ros311}"
ROS_PY_SHIM="${ROS_PY_SHIM:-$ROOT_DIR/ros_py39_shim}"
ROS_SETUP_BASH="${ROS_SETUP_BASH:-/opt/ros/noetic/setup.bash}"
if [ ! -f "$ROS_SETUP_BASH" ] && [ -f "/dev_vepfs/fly/zy/conda_envs/ros-noetic311/setup.bash" ]; then
  ROS_SETUP_BASH="/dev_vepfs/fly/zy/conda_envs/ros-noetic311/setup.bash"
fi
LOG_DIR="${OUTPUT_ROOT}/logs"
CASE_TIMEOUT_SEC="${CASE_TIMEOUT_SEC:-900}"
GROUNDING_DINO_PORT="${GROUNDING_DINO_PORT:-${GDINO_PORT:-12181}}"
BLIP2_ITM_PORT="${BLIP2_ITM_PORT:-${BLIP2_PORT:-12182}}"
MOBILE_SAM_PORT="${MOBILE_SAM_PORT:-${SAM_PORT:-12183}}"
YOLO_DETECTOR_PORT="${YOLO_DETECTOR_PORT:-${YOLO_PORT:-12184}}"
mkdir -p "$LOG_DIR"
mkdir -p "$(dirname "$SUMMARY_CSV")"

export NO_PROXY="127.0.0.1,localhost"
export no_proxy="127.0.0.1,localhost"
export ROS_MASTER_URI="http://127.0.0.1:${MASTER_PORT}"

if [ ! -f "$SUMMARY_CSV" ]; then
  echo 'dataset,target_episode_id,exit_code,result_text,success,count_steps,distance_to_goal,episode_id,label' > "$SUMMARY_CSV"
fi

stop_stack() {
  pkill -f "roscore -p ${MASTER_PORT}" >/dev/null 2>&1 || true
  pkill -f "ROS_MASTER_URI=http://127.0.0.1:${MASTER_PORT}" >/dev/null 2>&1 || true
}

start_stack() {
  stop_stack
  mkdir -p "$LOG_DIR"

  setsid -f env -u LD_LIBRARY_PATH -u PYTHONPATH \
    PATH="/usr/local/nvidia/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
    ROS_MASTER_URI="$ROS_MASTER_URI" \
    NO_PROXY="$NO_PROXY" no_proxy="$no_proxy" \
    bash -lc "source \"$ROS_SETUP_BASH\" && roscore -p ${MASTER_PORT}" \
    >"$LOG_DIR/roscore.log" 2>&1

  for _ in {1..30}; do
    if env -u LD_LIBRARY_PATH -u PYTHONPATH \
      PATH="/usr/local/nvidia/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
      ROS_MASTER_URI="$ROS_MASTER_URI" \
      NO_PROXY="$NO_PROXY" no_proxy="$no_proxy" \
      bash -lc "source \"$ROS_SETUP_BASH\" >/dev/null 2>&1 && rosparam list >/dev/null 2>&1"; then
      break
    fi
    sleep 1
  done

  setsid -f env -u LD_LIBRARY_PATH -u PYTHONPATH \
    PATH="/usr/local/nvidia/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
    ROS_MASTER_URI="$ROS_MASTER_URI" \
    NO_PROXY="$NO_PROXY" no_proxy="$no_proxy" \
    bash -lc "cd $ROOT_DIR && source \"$ROS_SETUP_BASH\" && source $CATKIN_DEVEL_DIR/setup.bash && roslaunch --wait exploration_manager exploration.launch" \
    >"$LOG_DIR/planner.log" 2>&1

  for _ in {1..60}; do
    if env -u LD_LIBRARY_PATH -u PYTHONPATH \
      PATH="/usr/local/nvidia/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
      ROS_MASTER_URI="$ROS_MASTER_URI" \
      NO_PROXY="$NO_PROXY" no_proxy="$no_proxy" \
      bash -lc "source \"$ROS_SETUP_BASH\" >/dev/null 2>&1 && rosnode list 2>/dev/null | grep -q /exploration_node"; then
      return 0
    fi
    sleep 1
  done

  echo "[STACK] failed to start planner on ${ROS_MASTER_URI}" >&2
  return 1
}

ensure_stack() {
  if env -u LD_LIBRARY_PATH -u PYTHONPATH \
    PATH="/usr/local/nvidia/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
    ROS_MASTER_URI="$ROS_MASTER_URI" \
    NO_PROXY="$NO_PROXY" no_proxy="$no_proxy" \
    bash -lc "source \"$ROS_SETUP_BASH\" >/dev/null 2>&1 && rosnode list 2>/dev/null | grep -q /exploration_node"; then
    return 0
  fi
  echo "[STACK] restarting ${DATASET} stack on ${ROS_MASTER_URI}" >&2
  start_stack
}

run_case() {
  local episode_id="$1"
  local case_dir="${OUTPUT_ROOT}/ep_${episode_id}"
  local case_log="${LOG_DIR}/ep_${episode_id}.log"
  rm -rf "$case_dir"
  mkdir -p "$case_dir"

  ensure_stack

  set +e
  env \
    PATH="/dev_vepfs/fly/zy/conda_envs/apexnav-ori-clean/bin:/usr/local/nvidia/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
    LD_LIBRARY_PATH="/dev_vepfs/fly/zy/conda_envs/apexnav-ori-clean/lib:$ROS_ENV_PREFIX/lib:$ROOT_DIR/$CATKIN_DEVEL_DIR/lib:/usr/local/nccl-rdma-sharp-plugins/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu" \
    CUDA_VISIBLE_DEVICES="$CUDA_DEVICE" \
    NO_PROXY="$NO_PROXY" \
    no_proxy="$no_proxy" \
    ROS_MASTER_URI="$ROS_MASTER_URI" \
    GROUNDING_DINO_PORT="$GROUNDING_DINO_PORT" \
    BLIP2_ITM_PORT="$BLIP2_ITM_PORT" \
    MOBILE_SAM_PORT="$MOBILE_SAM_PORT" \
    YOLO_DETECTOR_PORT="$YOLO_DETECTOR_PORT" \
    PYTHONPATH="$ROOT_DIR:$ROOT_DIR/MobileSAM:$ROOT_DIR/GroundingDINO:$ROOT_DIR/$CATKIN_DEVEL_DIR/lib/python3.11/site-packages:$ROS_PY_SHIM" \
    HF_HOME="${HF_HOME:-/dev_vepfs/fly/zy/hf_cache}" \
    TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-/dev_vepfs/fly/zy/hf_cache/transformers}" \
    HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-/dev_vepfs/fly/zy/hf_cache/hub}" \
    HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" \
    TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}" \
    bash -lc "cd $ROOT_DIR && timeout ${CASE_TIMEOUT_SEC}s $PYTHON_BIN -u $ROOT_DIR/habitat_evaluation.py --dataset $DATASET ++test_episode_id=$episode_id ++video_output_path=$case_dir need_video=false" >"$case_log" 2>&1
  local rc=$?
  set -e

  local result_text="missing_result"
  local success=""
  local count_steps=""
  local distance_to_goal=""
  local csv_episode_id=""
  local label=""

  if [ -f "$case_dir/episode_metrics.csv" ]; then
    local last_line
    last_line=$(tail -n 1 "$case_dir/episode_metrics.csv")
    IFS=',' read -r _scene csv_episode_id label result_text success _spl _soft distance_to_goal _reward _pass _near count_steps _max _time <<< "$last_line"
  fi

  echo "${DATASET},${episode_id},${rc},${result_text},${success},${count_steps},${distance_to_goal},${csv_episode_id},${label}" >> "$SUMMARY_CSV"
  echo "[CASE] dataset=${DATASET} target_episode_id=${episode_id} rc=${rc} result=${result_text} success=${success} steps=${count_steps} goal_dist=${distance_to_goal}"
}

start_stack
for episode_id in "${EPISODE_IDS[@]}"; do
  run_case "$episode_id"
  sleep 2
done

echo "[DONE] ${DATASET} exact-id batch finished. Summary: ${SUMMARY_CSV}"
