#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/dev_vepfs/fly/zy/ApexNav"
cd "$ROOT_DIR"

SESSION_NAME="${1:-apexnav_failed_hm3dv1_mp3d_$(date +%m%d_%H%M)}"

HM_MASTER_PORT="${HM_MASTER_PORT:-11411}"
MP_MASTER_PORT="${MP_MASTER_PORT:-11421}"
HM_CUDA="${HM_CUDA:-0}"
MP_CUDA="${MP_CUDA:-1}"
CASE_TIMEOUT_SEC="${CASE_TIMEOUT_SEC:-1200}"
VLM_MODE="${VLM_MODE:-reuse}"
GDINO_PORT="${GDINO_PORT:-12181}"
BLIP2_PORT="${BLIP2_PORT:-12182}"
SAM_PORT="${SAM_PORT:-12183}"
YOLO_PORT="${YOLO_PORT:-12184}"
if [[ "$VLM_MODE" == "reuse" ]]; then
  START_GDINO="${START_GDINO:-0}"
  START_BLIP2="${START_BLIP2:-0}"
  START_SAM="${START_SAM:-0}"
  START_YOLO="${START_YOLO:-0}"
  HM_DELAY_DEFAULT=5
  MP_DELAY_DEFAULT=10
else
  START_GDINO="${START_GDINO:-1}"
  START_BLIP2="${START_BLIP2:-1}"
  START_SAM="${START_SAM:-1}"
  START_YOLO="${START_YOLO:-1}"
  HM_DELAY_DEFAULT=15
  MP_DELAY_DEFAULT=20
fi
HM_BATCH_DELAY="${HM_BATCH_DELAY:-$HM_DELAY_DEFAULT}"
MP_BATCH_DELAY="${MP_BATCH_DELAY:-$MP_DELAY_DEFAULT}"

HM_INDEX_FILE="${HM_INDEX_FILE:-$ROOT_DIR/failed_absolute_ids.txt}"
MP_INDEX_FILE="${MP_INDEX_FILE:-$ROOT_DIR/debug_lists/mp3d_failed_test_epi_num.txt}"
HM_MAX_CASES="${HM_MAX_CASES:-}"
MP_MAX_CASES="${MP_MAX_CASES:-}"

PYTHON_BIN="${PYTHON_BIN:-/dev_vepfs/fly/zy/conda_envs/apexnav-ori-clean/bin/python}"

OUT_ROOT="videos/failed_parallel_${SESSION_NAME}"
HM_OUT="${OUT_ROOT}/hm3dv1"
MP_OUT="${OUT_ROOT}/mp3d"
LOG_DIR="logs/${SESSION_NAME}"
HM_SUMMARY="${LOG_DIR}/hm3dv1_summary.csv"
MP_SUMMARY="${LOG_DIR}/mp3d_summary.csv"

mkdir -p "$LOG_DIR" "$HM_OUT" "$MP_OUT"

if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
  tmux kill-session -t "$SESSION_NAME"
fi

COMMON_ENV="cd $ROOT_DIR && export NO_PROXY=127.0.0.1,localhost && export no_proxy=127.0.0.1,localhost && export CASE_TIMEOUT_SEC=$CASE_TIMEOUT_SEC && export PYTHONUNBUFFERED=1 && export GROUNDING_DINO_PORT=$GDINO_PORT && export BLIP2_ITM_PORT=$BLIP2_PORT && export MOBILE_SAM_PORT=$SAM_PORT && export YOLO_DETECTOR_PORT=$YOLO_PORT"

tmux new-session -d -s "$SESSION_NAME" -n control \
  "bash -lc 'echo session=$SESSION_NAME vlm_mode=$VLM_MODE gdino=$GDINO_PORT blip2=$BLIP2_PORT sam=$SAM_PORT yolo=$YOLO_PORT; echo start_flags gdino=$START_GDINO blip2=$START_BLIP2 sam=$START_SAM yolo=$START_YOLO; sleep infinity'"

if [[ "$START_GDINO" == "1" ]]; then
  tmux new-window -t "$SESSION_NAME" -n gdino \
    "bash -lc '$COMMON_ENV && $PYTHON_BIN -m vlm.detector.grounding_dino --port $GDINO_PORT 2>&1 | tee ${LOG_DIR}/gdino.log'"
fi
if [[ "$START_BLIP2" == "1" ]]; then
  tmux new-window -t "$SESSION_NAME" -n blip2 \
    "bash -lc '$COMMON_ENV && $PYTHON_BIN -m vlm.itm.blip2itm --port $BLIP2_PORT 2>&1 | tee ${LOG_DIR}/blip2.log'"
fi
if [[ "$START_SAM" == "1" ]]; then
  tmux new-window -t "$SESSION_NAME" -n sam \
    "bash -lc '$COMMON_ENV && $PYTHON_BIN -m vlm.segmentor.sam --port $SAM_PORT 2>&1 | tee ${LOG_DIR}/sam.log'"
fi
if [[ "$START_YOLO" == "1" ]]; then
  tmux new-window -t "$SESSION_NAME" -n yolov7 \
    "bash -lc '$COMMON_ENV && $PYTHON_BIN -m vlm.detector.yolov7 --port $YOLO_PORT 2>&1 | tee ${LOG_DIR}/yolov7.log'"
fi

tmux new-window -t "$SESSION_NAME" -n hm3dv1 \
  "bash -lc '$COMMON_ENV && sleep $HM_BATCH_DELAY && scripts/run_failed_list_batch.sh hm3dv1 $HM_MASTER_PORT $HM_CUDA $HM_OUT $HM_SUMMARY $HM_INDEX_FILE \"$HM_MAX_CASES\" 2>&1 | tee ${LOG_DIR}/hm3dv1_batch.log'"
tmux new-window -t "$SESSION_NAME" -n mp3d \
  "bash -lc '$COMMON_ENV && sleep $MP_BATCH_DELAY && scripts/run_failed_list_batch.sh mp3d $MP_MASTER_PORT $MP_CUDA $MP_OUT $MP_SUMMARY $MP_INDEX_FILE \"$MP_MAX_CASES\" 2>&1 | tee ${LOG_DIR}/mp3d_batch.log'"

# Progress watcher
tmux new-window -t "$SESSION_NAME" -n watch \
  "HM_SUMMARY='$HM_SUMMARY' MP_SUMMARY='$MP_SUMMARY' HM_OUT='$HM_OUT' MP_OUT='$MP_OUT' SESSION_NAME='$SESSION_NAME' bash -lc 'cd $ROOT_DIR; while true; do
    date \"+%F %T\";
    echo \"session=\$SESSION_NAME\";
    for s in hm3dv1 mp3d; do
      if [ \"\$s\" = \"hm3dv1\" ]; then summary=\"\$HM_SUMMARY\"; out=\"\$HM_OUT\"; else summary=\"\$MP_SUMMARY\"; out=\"\$MP_OUT\"; fi;
      done_rows=0; succ=0; timeout=0; stepout=0; stuck=0;
      if [ -f \"\$summary\" ]; then
        done_rows=\$((\$(wc -l < \"\$summary\") - 1));
        succ=\$(awk -F, \"NR>1 && \$5==1 {s++} END {print s+0}\" \"\$summary\");
        timeout=\$(awk -F, \"NR>1 && \$3==124 {c++} END {print c+0}\" \"\$summary\");
        stepout=\$(awk -F, \"NR>1 && \$4==\\\"stepout feasible\\\" {c++} END {print c+0}\" \"\$summary\");
        stuck=\$(awk -F, \"NR>1 && \$4==\\\"stucking\\\" {c++} END {print c+0}\" \"\$summary\");
      fi;
      logs=0;
      if [ -d \"\$out/logs\" ]; then logs=\$(find \"\$out/logs\" -maxdepth 1 -type f -name \"ep_*.log\" | wc -l); fi;
      echo \"\$s: done=\$done_rows success=\$succ timeout124=\$timeout stepout=\$stepout stucking=\$stuck case_logs=\$logs\";
    done;
    echo \"---\";
    sleep 120;
  done'"

tmux select-window -t "$SESSION_NAME":watch

echo "Started session: $SESSION_NAME"
echo "VLM mode:       $VLM_MODE"
echo "VLM ports:      gdino=$GDINO_PORT blip2=$BLIP2_PORT sam=$SAM_PORT yolo=$YOLO_PORT"
echo "VLM start:      gdino=$START_GDINO blip2=$START_BLIP2 sam=$START_SAM yolo=$START_YOLO"
echo "HM3Dv1 index:   $HM_INDEX_FILE"
echo "MP3D index:     $MP_INDEX_FILE"
echo "HM3Dv1 summary: $HM_SUMMARY"
echo "MP3D summary:   $MP_SUMMARY"
echo "Output root:    $OUT_ROOT"
echo "Logs:           $LOG_DIR"
echo "Attach:         tmux attach -t $SESSION_NAME"
