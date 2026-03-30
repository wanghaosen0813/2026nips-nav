#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/dev_vepfs/fly/zy/ApexNav"
cd "$ROOT_DIR"

SESSION_NAME="${1:-apexnav_stepout_ablation_$(date +%m%d_%H%M)}"
MASTER_PORT="${2:-11331}"
EPS_CSV="${3:-99,100,102,107,111,112,113,116,117,120}"

BASE_OUT="videos/ablation_stepout_base_500_hm3dv1_${SESSION_NAME}"
TUNE_OUT="videos/ablation_stepout_tuned_700_hm3dv1_${SESSION_NAME}"
LOG_DIR="logs/${SESSION_NAME}"
mkdir -p "$LOG_DIR"

if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
  tmux kill-session -t "$SESSION_NAME"
fi

EPS_LIST="${EPS_CSV//,/ }"
COMMON_ENV="cd $ROOT_DIR && eval \"\$(conda shell.zsh hook)\" && conda activate apexnav && source /opt/ros/noetic/setup.zsh && source devel/setup.zsh && export NO_PROXY=127.0.0.1,localhost && export no_proxy=127.0.0.1,localhost && export ROS_MASTER_URI=http://127.0.0.1:${MASTER_PORT} && export CUDA_VISIBLE_DEVICES=1"

tmux new-session -d -s "$SESSION_NAME" -n core "zsh -lc '$COMMON_ENV && roscore -p ${MASTER_PORT}'"
tmux new-window -t "$SESSION_NAME":1 -n planner "zsh -lc '$COMMON_ENV && sleep 2 && roslaunch exploration_manager exploration.launch 2>&1 | tee ${LOG_DIR}/planner.log'"
tmux new-window -t "$SESSION_NAME":2 -n eval "zsh -lc '$COMMON_ENV && sleep 8 && for ep in ${EPS_LIST}; do echo [BASE500] ep=\$ep; python -u habitat_evaluation.py --dataset hm3dv1 test_epi_num=\$ep ++video_output_path=${BASE_OUT} need_video=true habitat.environment.max_episode_steps=500 2>&1 | tee -a ${LOG_DIR}/eval_base500.log; sleep 2; done; for ep in ${EPS_LIST}; do echo [TUNE700] ep=\$ep; python -u habitat_evaluation.py --dataset hm3dv1 test_epi_num=\$ep ++video_output_path=${TUNE_OUT} need_video=true habitat.environment.max_episode_steps=700 2>&1 | tee -a ${LOG_DIR}/eval_tuned700.log; sleep 2; done'"
tmux new-window -t "$SESSION_NAME":3 -n watch "zsh -lc 'cd $ROOT_DIR; while true; do date +%F\ %T; for d in ${BASE_OUT} ${TUNE_OUT}; do echo == \$d ==; f=\$d/episode_metrics.csv; if [ -f \$f ]; then rows=\$((\$(wc -l < \$f) - 1)); succ=\$(awk -F, "NR>1 {s+=\$5} END {print s+0}" \$f); echo done=\$rows success=\$succ; else echo done=0 success=0; fi; done; echo ---; sleep 120; done'"

tmux select-window -t "$SESSION_NAME":watch || true

echo "Started session: $SESSION_NAME"
echo "BASE_OUT=$BASE_OUT"
echo "TUNE_OUT=$TUNE_OUT"
echo "LOG_DIR=$LOG_DIR"
echo "Attach: tmux attach -t $SESSION_NAME"
