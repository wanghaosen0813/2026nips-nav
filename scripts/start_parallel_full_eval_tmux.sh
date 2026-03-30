#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/dev_vepfs/fly/zy/ApexNav"
cd "$ROOT_DIR"

SESSION_NAME="${1:-apexnav_parallel_full_$(date +%m%d_%H%M)}"
TAG="${SESSION_NAME}"

HM_MASTER_PORT=11311
MP_MASTER_PORT=11321

HM_OUT="videos/full_parallel_hm3dv1_${TAG}"
MP_OUT="videos/full_parallel_mp3d_${TAG}"
LOG_DIR="logs/${SESSION_NAME}"
mkdir -p "$LOG_DIR"

if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
  tmux kill-session -t "$SESSION_NAME"
fi

pkill -f "habitat_evaluation.py" || true

HM_ENV="cd $ROOT_DIR && source /root/miniconda3/etc/profile.d/conda.sh && conda activate apexnav && source /opt/ros/noetic/setup.zsh && source devel/setup.zsh && export NO_PROXY=127.0.0.1,localhost && export no_proxy=127.0.0.1,localhost && export ROS_MASTER_URI=http://127.0.0.1:${HM_MASTER_PORT}"
MP_ENV="cd $ROOT_DIR && source /root/miniconda3/etc/profile.d/conda.sh && conda activate apexnav && source /opt/ros/noetic/setup.zsh && source devel/setup.zsh && export NO_PROXY=127.0.0.1,localhost && export no_proxy=127.0.0.1,localhost && export ROS_MASTER_URI=http://127.0.0.1:${MP_MASTER_PORT}"

# HM3Dv1 stack
tmux new-session -d -s "$SESSION_NAME" -n core_hm "${HM_ENV} && roscore -p ${HM_MASTER_PORT}"
tmux new-window -t "$SESSION_NAME":1 -n planner_hm "${HM_ENV} && sleep 2 && roslaunch exploration_manager exploration.launch 2>&1 | tee ${LOG_DIR}/planner_hm3dv1.log"
tmux new-window -t "$SESSION_NAME":2 -n eval_hm "${HM_ENV} && sleep 8 && python -u habitat_evaluation.py --dataset hm3dv1 habitat.environment.iterator_options.shuffle=true ++video_output_path=${HM_OUT} need_video=true 2>&1 | tee ${LOG_DIR}/eval_hm3dv1.log"

# MP3D stack
tmux new-window -t "$SESSION_NAME":3 -n core_mp "${MP_ENV} && roscore -p ${MP_MASTER_PORT}"
tmux new-window -t "$SESSION_NAME":4 -n planner_mp "${MP_ENV} && sleep 2 && roslaunch exploration_manager exploration.launch 2>&1 | tee ${LOG_DIR}/planner_mp3d.log"
tmux new-window -t "$SESSION_NAME":5 -n eval_mp "${MP_ENV} && sleep 8 && python -u habitat_evaluation.py --dataset mp3d habitat.environment.iterator_options.shuffle=true ++video_output_path=${MP_OUT} need_video=true 2>&1 | tee ${LOG_DIR}/eval_mp3d.log"

# Progress watcher
tmux new-window -t "$SESSION_NAME":6 -n watch "bash -lc 'cd $ROOT_DIR && while true; do date \"+%F %T\"; \
  hm_rows=0; mp_rows=0; \
  if [ -f \"$HM_OUT/episode_metrics.csv\" ]; then hm_rows=\$((\$(wc -l < \"$HM_OUT/episode_metrics.csv\") - 1)); fi; \
  if [ -f \"$MP_OUT/episode_metrics.csv\" ]; then mp_rows=\$((\$(wc -l < \"$MP_OUT/episode_metrics.csv\") - 1)); fi; \
  hm_mp4=0; mp_mp4=0; \
  if [ -d \"$HM_OUT\" ]; then hm_mp4=\$(find \"$HM_OUT\" -type f -name \"*.mp4\" | wc -l); fi; \
  if [ -d \"$MP_OUT\" ]; then mp_mp4=\$(find \"$MP_OUT\" -type f -name \"*.mp4\" | wc -l); fi; \
  echo hm3dv1_done=\$hm_rows hm3dv1_mp4=\$hm_mp4; \
  echo mp3d_done=\$mp_rows mp3d_mp4=\$mp_mp4; \
  echo ---; sleep 120; done'"

tmux select-window -t "$SESSION_NAME":6

echo "Started tmux session: $SESSION_NAME"
echo "HM3Dv1 output: $HM_OUT"
echo "MP3D output:  $MP_OUT"
echo "Logs:         $LOG_DIR"
echo "Attach with:  tmux attach -t $SESSION_NAME"
