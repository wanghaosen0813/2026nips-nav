#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/dev_vepfs/fly/zy/ApexNav}"
cd "$ROOT_DIR"

SESSION_NAME="${1:-apexnav_parallel_local_$(date +%m%d_%H%M)}"
TMUX_BIN="${TMUX_BIN:-/usr/bin/tmux}"

ROS_ENV_PREFIX="${ROS_ENV_PREFIX:-/dev_vepfs/fly/zy/conda_envs/ros-noetic311}"
EVAL_ENV_PREFIX="${EVAL_ENV_PREFIX:-/dev_vepfs/fly/zy/conda_envs/apexnav-ori-clean}"
EVAL_PYTHON="${EVAL_PYTHON:-$EVAL_ENV_PREFIX/bin/python}"
CATKIN_DEVEL_DIR="${CATKIN_DEVEL_DIR:-devel_ros311}"
ROS_PY_SHIM="${ROS_PY_SHIM:-$ROOT_DIR/ros_py39_shim}"

HM_MASTER_PORT="${HM_MASTER_PORT:-11311}"
MP_MASTER_PORT="${MP_MASTER_PORT:-11321}"
EVAL_START_DELAY="${EVAL_START_DELAY:-45}"
SKIP_VLM_START="${SKIP_VLM_START:-1}"
NEED_VIDEO="${NEED_VIDEO:-false}"
BENCHMARK_MODE="${BENCHMARK_MODE:-true}"
VIS_CLOUD="${VIS_CLOUD:-false}"

HM_OUT="videos/full_parallel_hm3dv1_${SESSION_NAME}"
MP_OUT="videos/full_parallel_mp3d_${SESSION_NAME}"
LOG_DIR="logs/${SESSION_NAME}"
mkdir -p "$LOG_DIR"

if [[ ! -x "$EVAL_PYTHON" ]]; then
  echo "Missing eval python: $EVAL_PYTHON" >&2
  exit 1
fi

if [[ ! -d "$ROS_ENV_PREFIX" ]]; then
  echo "Missing ROS env: $ROS_ENV_PREFIX" >&2
  exit 1
fi

if [[ ! -f "$ROOT_DIR/$CATKIN_DEVEL_DIR/setup.bash" ]]; then
  echo "Missing catkin setup: $ROOT_DIR/$CATKIN_DEVEL_DIR/setup.bash" >&2
  exit 1
fi

if [[ ! -d "$ROS_PY_SHIM" ]]; then
  echo "Missing ROS Python shim: $ROS_PY_SHIM" >&2
  exit 1
fi

tmux_safe() {
  env -u LD_LIBRARY_PATH -u PYTHONPATH "$TMUX_BIN" "$@"
}

if tmux_safe has-session -t "$SESSION_NAME" 2>/dev/null; then
  tmux_safe kill-session -t "$SESSION_NAME"
fi

pkill -f "habitat_evaluation.py" || true

COMMON_PROXY="export NO_PROXY=127.0.0.1,localhost && export no_proxy=127.0.0.1,localhost"
COMMON_HF="export HF_HOME=/dev_vepfs/fly/zy/hf_cache && export TRANSFORMERS_CACHE=/dev_vepfs/fly/zy/hf_cache/transformers && export HUGGINGFACE_HUB_CACHE=/dev_vepfs/fly/zy/hf_cache/hub && export HF_HUB_OFFLINE=1 && export TRANSFORMERS_OFFLINE=1"
COMMON_REPO="export PYTHONUNBUFFERED=1 && export PYTHONPATH=\"$ROOT_DIR:$ROOT_DIR/MobileSAM:$ROOT_DIR/GroundingDINO:${PYTHONPATH:-}\""
WAIT_FOR_MASTER='until rosparam list >/dev/null 2>&1; do sleep 1; done'

ROS_BOOTSTRAP="source /dev_vepfs/fly/miniconda3/etc/profile.d/conda.sh && conda activate $ROS_ENV_PREFIX && export PATH=\"$ROS_ENV_PREFIX/bin:\$PATH\" && export LD_LIBRARY_PATH=\"$ROS_ENV_PREFIX/lib:$ROOT_DIR/$CATKIN_DEVEL_DIR/lib:\${LD_LIBRARY_PATH:-}\" && export CMAKE_PREFIX_PATH=\"$ROS_ENV_PREFIX:\${CMAKE_PREFIX_PATH:-}\" && export CATKIN_SETUP_UTIL_ARGS=--extend && source $ROOT_DIR/$CATKIN_DEVEL_DIR/setup.bash && unset CATKIN_SETUP_UTIL_ARGS"
EVAL_BOOTSTRAP="source /dev_vepfs/fly/miniconda3/etc/profile.d/conda.sh && conda activate $EVAL_ENV_PREFIX && export PATH=\"$EVAL_ENV_PREFIX/bin:\$PATH\" && export LD_LIBRARY_PATH=\"$EVAL_ENV_PREFIX/lib:$ROS_ENV_PREFIX/lib:$ROOT_DIR/$CATKIN_DEVEL_DIR/lib:/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu:\${LD_LIBRARY_PATH:-}\" && export CMAKE_PREFIX_PATH=\"$ROS_ENV_PREFIX:\${CMAKE_PREFIX_PATH:-}\" && export PYTHONPATH=\"$ROOT_DIR:$ROOT_DIR/MobileSAM:$ROOT_DIR/GroundingDINO:$ROOT_DIR/$CATKIN_DEVEL_DIR/lib/python3.11/site-packages:$ROS_PY_SHIM:\${PYTHONPATH:-}\""

VLM_ENV="cd $ROOT_DIR && $COMMON_PROXY && $COMMON_HF && $COMMON_REPO && $EVAL_BOOTSTRAP"
HM_ROS_ENV="cd $ROOT_DIR && $COMMON_PROXY && $COMMON_HF && $COMMON_REPO && $ROS_BOOTSTRAP && export ROS_MASTER_URI=http://127.0.0.1:${HM_MASTER_PORT}"
MP_ROS_ENV="cd $ROOT_DIR && $COMMON_PROXY && $COMMON_HF && $COMMON_REPO && $ROS_BOOTSTRAP && export ROS_MASTER_URI=http://127.0.0.1:${MP_MASTER_PORT}"
HM_EVAL_ENV="cd $ROOT_DIR && $COMMON_PROXY && $COMMON_HF && $COMMON_REPO && $EVAL_BOOTSTRAP && export ROS_MASTER_URI=http://127.0.0.1:${HM_MASTER_PORT}"
MP_EVAL_ENV="cd $ROOT_DIR && $COMMON_PROXY && $COMMON_HF && $COMMON_REPO && $EVAL_BOOTSTRAP && export ROS_MASTER_URI=http://127.0.0.1:${MP_MASTER_PORT}"

# Shared VLM services
tmux_safe new-session -d -s "$SESSION_NAME" -n gdino \
  "bash -lc '$VLM_ENV && $EVAL_PYTHON -u -m vlm.detector.grounding_dino --port 12181 2>&1 | tee ${LOG_DIR}/gdino.log'"
tmux_safe new-window -t "$SESSION_NAME":1 -n blip2 \
  "bash -lc '$VLM_ENV && $EVAL_PYTHON -u -m vlm.itm.blip2itm --port 12182 2>&1 | tee ${LOG_DIR}/blip2.log'"
tmux_safe new-window -t "$SESSION_NAME":2 -n sam \
  "bash -lc '$VLM_ENV && $EVAL_PYTHON -u -m vlm.segmentor.sam --port 12183 2>&1 | tee ${LOG_DIR}/sam.log'"
tmux_safe new-window -t "$SESSION_NAME":3 -n yolov7 \
  "bash -lc '$VLM_ENV && $EVAL_PYTHON -u -m vlm.detector.yolov7 --port 12184 2>&1 | tee ${LOG_DIR}/yolov7.log'"

# HM3Dv1
tmux_safe new-window -t "$SESSION_NAME":4 -n core_hm \
  "bash -lc '$HM_ROS_ENV && sleep 10 && roscore -p ${HM_MASTER_PORT} 2>&1 | tee ${LOG_DIR}/core_hm3dv1.log'"
tmux_safe new-window -t "$SESSION_NAME":5 -n planner_hm \
  "bash -lc '$HM_ROS_ENV && sleep 18 && ${WAIT_FOR_MASTER} && rosparam set /executive/benchmark_mode ${BENCHMARK_MODE} && rosparam set /object/vis_cloud ${VIS_CLOUD} && roslaunch exploration_manager exploration.launch 2>&1 | tee ${LOG_DIR}/planner_hm3dv1.log'"
tmux_safe new-window -t "$SESSION_NAME":6 -n eval_hm \
  "bash -lc '$HM_EVAL_ENV && sleep ${EVAL_START_DELAY} && $EVAL_PYTHON -u habitat_evaluation.py --dataset hm3dv1 habitat.environment.iterator_options.shuffle=true ++video_output_path=${HM_OUT} need_video=${NEED_VIDEO} 2>&1 | tee ${LOG_DIR}/eval_hm3dv1.log'"

# MP3D
tmux_safe new-window -t "$SESSION_NAME":7 -n core_mp \
  "bash -lc '$MP_ROS_ENV && sleep 12 && roscore -p ${MP_MASTER_PORT} 2>&1 | tee ${LOG_DIR}/core_mp3d.log'"
tmux_safe new-window -t "$SESSION_NAME":8 -n planner_mp \
  "bash -lc '$MP_ROS_ENV && sleep 20 && ${WAIT_FOR_MASTER} && rosparam set /executive/benchmark_mode ${BENCHMARK_MODE} && rosparam set /object/vis_cloud ${VIS_CLOUD} && roslaunch exploration_manager exploration.launch 2>&1 | tee ${LOG_DIR}/planner_mp3d.log'"
tmux_safe new-window -t "$SESSION_NAME":9 -n eval_mp \
  "bash -lc '$MP_EVAL_ENV && sleep ${EVAL_START_DELAY} && $EVAL_PYTHON -u habitat_evaluation.py --dataset mp3d habitat.environment.iterator_options.shuffle=true ++video_output_path=${MP_OUT} need_video=${NEED_VIDEO} 2>&1 | tee ${LOG_DIR}/eval_mp3d.log'"

tmux_safe new-window -t "$SESSION_NAME":10 -n watch \
  "bash -lc 'cd $ROOT_DIR && while true; do date \"+%F %T\"; \
  hm_rows=0; mp_rows=0; \
  if [ -f \"$HM_OUT/episode_metrics.csv\" ]; then hm_rows=\$((\$(wc -l < \"$HM_OUT/episode_metrics.csv\") - 1)); fi; \
  if [ -f \"$MP_OUT/episode_metrics.csv\" ]; then mp_rows=\$((\$(wc -l < \"$MP_OUT/episode_metrics.csv\") - 1)); fi; \
  echo hm3dv1_done=\$hm_rows; \
  echo mp3d_done=\$mp_rows; \
  echo ---; sleep 120; done'"

tmux_safe select-window -t "$SESSION_NAME":10

echo "Started tmux session: $SESSION_NAME"
echo "ROS env:        $ROS_ENV_PREFIX"
echo "Eval env:       $EVAL_ENV_PREFIX"
echo "Catkin devel:   $CATKIN_DEVEL_DIR"
echo "ROS py shim:    $ROS_PY_SHIM"
echo "Eval delay:     ${EVAL_START_DELAY}s"
echo "Skip VLM start: ${SKIP_VLM_START}"
echo "Need video:     ${NEED_VIDEO}"
echo "Benchmark mode: ${BENCHMARK_MODE}"
echo "HM3Dv1 output:  $HM_OUT"
echo "MP3D output:    $MP_OUT"
echo "Logs:           $LOG_DIR"
echo "Attach with:    tmux attach -t $SESSION_NAME"
