#!/usr/bin/env zsh
set -euo pipefail

ROOT_DIR="${1:-/dev_vepfs/fly/zy/ApexNav}"
MASTER_PORT="${2:-11331}"
BASE_OUT="${3:?BASE_OUT required}"
TUNE_OUT="${4:?TUNE_OUT required}"
LOG_DIR="${5:?LOG_DIR required}"
EPS_CSV="${6:-99,100,102,107,111,112,113,116,117,120}"

cd "$ROOT_DIR"

eval "$(conda shell.zsh hook)"
conda activate apexnav
source /opt/ros/noetic/setup.zsh
source devel/setup.zsh

export ROS_MASTER_URI="http://127.0.0.1:${MASTER_PORT}"
export NO_PROXY="127.0.0.1,localhost"
export no_proxy="127.0.0.1,localhost"
export CUDA_VISIBLE_DEVICES="1"

python -c "import rospy; print('rospy_ok')"

eps_list=(${(s:,:)EPS_CSV})

for ep in $eps_list; do
  echo "[BASE500] ep=$ep"
  python -u habitat_evaluation.py --dataset hm3dv1 test_epi_num=$ep ++video_output_path=$BASE_OUT need_video=true habitat.environment.max_episode_steps=500 2>&1 | tee -a "$LOG_DIR/eval_base500.log"
  sleep 2
done

for ep in $eps_list; do
  echo "[TUNE700] ep=$ep"
  python -u habitat_evaluation.py --dataset hm3dv1 test_epi_num=$ep ++video_output_path=$TUNE_OUT need_video=true habitat.environment.max_episode_steps=700 2>&1 | tee -a "$LOG_DIR/eval_tuned700.log"
  sleep 2
done
