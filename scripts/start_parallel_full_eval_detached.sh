#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/dev_vepfs/fly/zy/ApexNav}"
cd "$ROOT_DIR"

TAG="${1:-apexnav_full_detached_$(date +%m%d_%H%M)}"

ROS_ENV_PREFIX="${ROS_ENV_PREFIX:-/dev_vepfs/fly/zy/conda_envs/ros-noetic311}"
EVAL_ENV_PREFIX="${EVAL_ENV_PREFIX:-/dev_vepfs/fly/zy/conda_envs/apexnav-ori-clean}"
EVAL_PYTHON="${EVAL_PYTHON:-$EVAL_ENV_PREFIX/bin/python}"
CATKIN_DEVEL_DIR="${CATKIN_DEVEL_DIR:-devel_ros311}"
ROS_PY_SHIM="${ROS_PY_SHIM:-$ROOT_DIR/ros_py39_shim}"

HM_MASTER_PORT="${HM_MASTER_PORT:-11311}"
MP_MASTER_PORT="${MP_MASTER_PORT:-11321}"
EVAL_START_DELAY="${EVAL_START_DELAY:-45}"
NEED_VIDEO="${NEED_VIDEO:-false}"
BENCHMARK_MODE="${BENCHMARK_MODE:-true}"
VIS_CLOUD="${VIS_CLOUD:-false}"

GDINO_PORT="${GDINO_PORT:-12181}"
BLIP2_PORT="${BLIP2_PORT:-12182}"
SAM_PORT="${SAM_PORT:-12183}"
YOLO_PORT="${YOLO_PORT:-12184}"

HM_OUT="videos/full_parallel_hm3dv1_${TAG}"
MP_OUT="videos/full_parallel_mp3d_${TAG}"
LOG_DIR="logs/${TAG}"
mkdir -p "$LOG_DIR"

COMMON_PROXY="export NO_PROXY=127.0.0.1,localhost && export no_proxy=127.0.0.1,localhost"
COMMON_HF="export HF_HOME=/dev_vepfs/fly/zy/hf_cache && export TRANSFORMERS_CACHE=/dev_vepfs/fly/zy/hf_cache/transformers && export HUGGINGFACE_HUB_CACHE=/dev_vepfs/fly/zy/hf_cache/hub && export HF_HUB_OFFLINE=1 && export TRANSFORMERS_OFFLINE=1"
COMMON_REPO="export PYTHONUNBUFFERED=1 && export PYTHONPATH=\"$ROOT_DIR:$ROOT_DIR/MobileSAM:$ROOT_DIR/GroundingDINO:${PYTHONPATH:-}\""

ROS_BOOTSTRAP="source /dev_vepfs/fly/miniconda3/etc/profile.d/conda.sh && conda activate $ROS_ENV_PREFIX && export PATH=\"$ROS_ENV_PREFIX/bin:\$PATH\" && export LD_LIBRARY_PATH=\"$ROS_ENV_PREFIX/lib:$ROOT_DIR/$CATKIN_DEVEL_DIR/lib:\${LD_LIBRARY_PATH:-}\" && export CMAKE_PREFIX_PATH=\"$ROS_ENV_PREFIX:\${CMAKE_PREFIX_PATH:-}\" && export CATKIN_SETUP_UTIL_ARGS=--extend && source $ROOT_DIR/$CATKIN_DEVEL_DIR/setup.bash && unset CATKIN_SETUP_UTIL_ARGS"
EVAL_BOOTSTRAP="source /dev_vepfs/fly/miniconda3/etc/profile.d/conda.sh && conda activate $EVAL_ENV_PREFIX && export PATH=\"$EVAL_ENV_PREFIX/bin:\$PATH\" && export LD_LIBRARY_PATH=\"$EVAL_ENV_PREFIX/lib:$ROS_ENV_PREFIX/lib:$ROOT_DIR/$CATKIN_DEVEL_DIR/lib:/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu:\${LD_LIBRARY_PATH:-}\" && export CMAKE_PREFIX_PATH=\"$ROS_ENV_PREFIX:\${CMAKE_PREFIX_PATH:-}\" && export PYTHONPATH=\"$ROOT_DIR:$ROOT_DIR/MobileSAM:$ROOT_DIR/GroundingDINO:$ROOT_DIR/$CATKIN_DEVEL_DIR/lib/python3.11/site-packages:$ROS_PY_SHIM:\${PYTHONPATH:-}\""

start_detached() {
  local log_file="$1"
  shift
  setsid -f bash -lc "$*" >"$log_file" 2>&1
}

pkill -f "videos/full_parallel_hm3dv1_${TAG}" >/dev/null 2>&1 || true
pkill -f "videos/full_parallel_mp3d_${TAG}" >/dev/null 2>&1 || true

start_detached "$LOG_DIR/gdino.log" \
  "cd \"$ROOT_DIR\" && $COMMON_PROXY && $COMMON_HF && $COMMON_REPO && $EVAL_BOOTSTRAP && \"$EVAL_PYTHON\" -u -m vlm.detector.grounding_dino --port $GDINO_PORT"
start_detached "$LOG_DIR/blip2.log" \
  "cd \"$ROOT_DIR\" && $COMMON_PROXY && $COMMON_HF && $COMMON_REPO && $EVAL_BOOTSTRAP && \"$EVAL_PYTHON\" -u -m vlm.itm.blip2itm --port $BLIP2_PORT"
start_detached "$LOG_DIR/sam.log" \
  "cd \"$ROOT_DIR\" && $COMMON_PROXY && $COMMON_HF && $COMMON_REPO && $EVAL_BOOTSTRAP && \"$EVAL_PYTHON\" -u -m vlm.segmentor.sam --port $SAM_PORT"
start_detached "$LOG_DIR/yolov7.log" \
  "cd \"$ROOT_DIR\" && $COMMON_PROXY && $COMMON_HF && $COMMON_REPO && $EVAL_BOOTSTRAP && \"$EVAL_PYTHON\" -u -m vlm.detector.yolov7 --port $YOLO_PORT"

start_detached "$LOG_DIR/core_hm3dv1.log" \
  "cd \"$ROOT_DIR\" && $COMMON_PROXY && $COMMON_HF && $COMMON_REPO && $ROS_BOOTSTRAP && export ROS_MASTER_URI=http://127.0.0.1:$HM_MASTER_PORT && sleep 10 && roscore -p $HM_MASTER_PORT"
start_detached "$LOG_DIR/core_mp3d.log" \
  "cd \"$ROOT_DIR\" && $COMMON_PROXY && $COMMON_HF && $COMMON_REPO && $ROS_BOOTSTRAP && export ROS_MASTER_URI=http://127.0.0.1:$MP_MASTER_PORT && sleep 12 && roscore -p $MP_MASTER_PORT"

start_detached "$LOG_DIR/planner_hm3dv1.log" \
  "cd \"$ROOT_DIR\" && $COMMON_PROXY && $COMMON_HF && $COMMON_REPO && $ROS_BOOTSTRAP && export ROS_MASTER_URI=http://127.0.0.1:$HM_MASTER_PORT && sleep 18 && until rosparam list >/dev/null 2>&1; do sleep 1; done && rosparam set /executive/benchmark_mode $BENCHMARK_MODE && rosparam set /object/vis_cloud $VIS_CLOUD && roslaunch exploration_manager exploration.launch"
start_detached "$LOG_DIR/planner_mp3d.log" \
  "cd \"$ROOT_DIR\" && $COMMON_PROXY && $COMMON_HF && $COMMON_REPO && $ROS_BOOTSTRAP && export ROS_MASTER_URI=http://127.0.0.1:$MP_MASTER_PORT && sleep 20 && until rosparam list >/dev/null 2>&1; do sleep 1; done && rosparam set /executive/benchmark_mode $BENCHMARK_MODE && rosparam set /object/vis_cloud $VIS_CLOUD && roslaunch exploration_manager exploration.launch"

start_detached "$LOG_DIR/eval_hm3dv1.log" \
  "cd \"$ROOT_DIR\" && $COMMON_PROXY && $COMMON_HF && $COMMON_REPO && $EVAL_BOOTSTRAP && export ROS_MASTER_URI=http://127.0.0.1:$HM_MASTER_PORT && sleep $EVAL_START_DELAY && \"$EVAL_PYTHON\" -u habitat_evaluation.py --dataset hm3dv1 habitat.environment.iterator_options.shuffle=true ++video_output_path=$HM_OUT need_video=$NEED_VIDEO"
start_detached "$LOG_DIR/eval_mp3d.log" \
  "cd \"$ROOT_DIR\" && $COMMON_PROXY && $COMMON_HF && $COMMON_REPO && $EVAL_BOOTSTRAP && export ROS_MASTER_URI=http://127.0.0.1:$MP_MASTER_PORT && sleep $EVAL_START_DELAY && \"$EVAL_PYTHON\" -u habitat_evaluation.py --dataset mp3d habitat.environment.iterator_options.shuffle=true ++video_output_path=$MP_OUT need_video=$NEED_VIDEO"

echo "Started detached full eval tag: $TAG"
echo "HM3Dv1 output: $HM_OUT"
echo "MP3D output:   $MP_OUT"
echo "Logs:          $LOG_DIR"
