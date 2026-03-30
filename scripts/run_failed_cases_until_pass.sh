#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "Usage: $0 CASES_CSV OUTPUT_ROOT" >&2
  exit 1
fi

CASES_CSV="$1"
OUTPUT_ROOT="$2"

ROOT_DIR="/dev_vepfs/fly/zy/ApexNav"
RUN_BATCH="$ROOT_DIR/scripts/run_exact_case_batch.sh"

HM_MASTER_PORT="${HM_MASTER_PORT:-12011}"
MP_MASTER_PORT="${MP_MASTER_PORT:-12021}"
HM_CUDA="${HM_CUDA:-0}"
MP_CUDA="${MP_CUDA:-1}"
MAX_ROUNDS="${MAX_ROUNDS:-20}"
STALL_ROUNDS_LIMIT="${STALL_ROUNDS_LIMIT:-2}"
CASE_TIMEOUT_SEC="${CASE_TIMEOUT_SEC:-900}"
GROUNDING_DINO_PORT="${GROUNDING_DINO_PORT:-${GDINO_PORT:-12181}}"
BLIP2_ITM_PORT="${BLIP2_ITM_PORT:-${BLIP2_PORT:-12182}}"
MOBILE_SAM_PORT="${MOBILE_SAM_PORT:-${SAM_PORT:-12183}}"
YOLO_DETECTOR_PORT="${YOLO_DETECTOR_PORT:-${YOLO_PORT:-12184}}"

mkdir -p "$OUTPUT_ROOT"

PENDING_CSV="${OUTPUT_ROOT}/pending_failed_cases.csv"
INITIAL_CSV="${OUTPUT_ROOT}/actionable_failed_cases.initial.csv"
LATEST_SUMMARY_CSV="${OUTPUT_ROOT}/retry_summary.latest.csv"
HALT_REASON_FILE="${OUTPUT_ROOT}/halt_reason.txt"

cp "$CASES_CSV" "$INITIAL_CSV"
cp "$CASES_CSV" "$PENDING_CSV"

normalize_pending() {
  local input_csv="$1"
  local output_csv="$2"
  local dropped_csv="$3"
  python - "$input_csv" "$output_csv" "$dropped_csv" <<'PY'
import csv
import sys
from pathlib import Path

input_csv = Path(sys.argv[1])
output_csv = Path(sys.argv[2])
dropped_csv = Path(sys.argv[3])

required = ["dataset", "scene_id", "episode_id", "label"]
base_fields = [
    "dataset",
    "scene_id",
    "episode_id",
    "label",
    "source_metrics",
    "result_text",
    "count_steps",
    "distance_to_goal",
    "last_exit_code",
    "last_round",
]

with input_csv.open(newline="", encoding="utf-8") as handle:
    reader = csv.DictReader(handle)
    input_fields = reader.fieldnames or []
    rows = list(reader)

output_fields = list(base_fields)
for field in input_fields:
    if field not in output_fields:
        output_fields.append(field)

dropped_fields = output_fields + ["drop_reason"]
supported_datasets = {"hm3dv1", "mp3d"}

latest = {}
latest_idx = {}
dropped = []
for idx, row in enumerate(rows):
    norm = {field: str(row.get(field, "") or "").strip() for field in output_fields}
    status = norm.get("status", "").lower()
    if status in {"resolved", "dropped"}:
        continue
    if any(not norm.get(field, "") for field in required):
        norm["drop_reason"] = "missing_required_key"
        dropped.append(norm)
        continue
    if norm["dataset"] not in supported_datasets:
        norm["drop_reason"] = "unsupported_dataset"
        dropped.append(norm)
        continue
    key = (norm["dataset"], norm["scene_id"], norm["episode_id"], norm["label"])
    latest[key] = norm
    latest_idx[key] = idx

ordered = [row for _, row in sorted(latest.items(), key=lambda item: latest_idx[item[0]])]
output_csv.parent.mkdir(parents=True, exist_ok=True)
dropped_csv.parent.mkdir(parents=True, exist_ok=True)
with output_csv.open("w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=output_fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(ordered)
with dropped_csv.open("w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=dropped_fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(dropped)
PY
}

split_by_dataset() {
  local input_csv="$1"
  local hm_csv="$2"
  local mp_csv="$3"
  python - "$input_csv" "$hm_csv" "$mp_csv" <<'PY'
import csv
import sys
from pathlib import Path

input_csv = Path(sys.argv[1])
hm_csv = Path(sys.argv[2])
mp_csv = Path(sys.argv[3])

rows = list(csv.DictReader(input_csv.open(newline="", encoding="utf-8")))
targets = {
    "hm3dv1": hm_csv,
    "mp3d": mp_csv,
}

for dataset, path in targets.items():
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["scene_id", "episode_id", "label"],
            lineterminator="\n",
        )
        writer.writeheader()
        for row in rows:
            if row.get("dataset", "").strip() != dataset:
                continue
            writer.writerow(
                {
                    "scene_id": row.get("scene_id", "").strip(),
                    "episode_id": row.get("episode_id", "").strip(),
                    "label": row.get("label", "").strip(),
                }
            )
PY
}

count_rows() {
  local csv_path="$1"
  python - "$csv_path" <<'PY'
import csv
import sys
from pathlib import Path

path = Path(sys.argv[1])
if not path.exists():
    print(0)
else:
    with path.open(newline="", encoding="utf-8") as handle:
        print(sum(1 for _ in csv.DictReader(handle)))
PY
}

merge_round_results() {
  local input_csv="$1"
  local dropped_csv="$2"
  local hm_summary="$3"
  local mp_summary="$4"
  local round_num="$5"
  local retry_summary_csv="$6"
  local next_pending_csv="$7"
  python - "$input_csv" "$dropped_csv" "$hm_summary" "$mp_summary" "$round_num" "$retry_summary_csv" "$next_pending_csv" <<'PY'
import csv
import sys
from pathlib import Path

input_csv = Path(sys.argv[1])
dropped_csv = Path(sys.argv[2])
hm_summary = Path(sys.argv[3])
mp_summary = Path(sys.argv[4])
round_num = int(sys.argv[5])
retry_summary_csv = Path(sys.argv[6])
next_pending_csv = Path(sys.argv[7])

with input_csv.open(newline="", encoding="utf-8") as handle:
    input_rows = list(csv.DictReader(handle))

def load_summary(path: Path):
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    out = {}
    for row in rows:
        key = (
            (row.get("dataset", "") or "").strip(),
            (row.get("target_scene_id", "") or "").strip(),
            (row.get("target_episode_id", "") or "").strip(),
            (row.get("target_label", "") or "").strip(),
        )
        out[key] = row
    return out

def load_dropped(path: Path):
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    out = {}
    for row in rows:
        key = (
            (row.get("dataset", "") or "").strip(),
            (row.get("scene_id", "") or "").strip(),
            (row.get("episode_id", "") or "").strip(),
            (row.get("label", "") or "").strip(),
        )
        out[key] = row
    return out

summary_by_key = {}
summary_by_key.update(load_summary(hm_summary))
summary_by_key.update(load_summary(mp_summary))
dropped_by_key = load_dropped(dropped_csv)

summary_fields = [
    "dataset",
    "scene_id",
    "episode_id",
    "label",
    "source_metrics",
    "initial_result_text",
    "initial_count_steps",
    "initial_distance_to_goal",
    "round",
    "status",
    "exit_code",
    "retry_result_text",
    "retry_success",
    "retry_count_steps",
    "retry_distance_to_goal",
    "retry_episode_id",
    "retry_label",
    "drop_reason",
]
pending_fields = [
    "dataset",
    "scene_id",
    "episode_id",
    "label",
    "source_metrics",
    "result_text",
    "count_steps",
    "distance_to_goal",
    "last_exit_code",
    "last_round",
]

retry_summary_csv.parent.mkdir(parents=True, exist_ok=True)
next_pending_csv.parent.mkdir(parents=True, exist_ok=True)

retry_rows = []
pending_rows = []
seen_keys = set()
for row in input_rows:
    dataset = (row.get("dataset", "") or "").strip()
    scene_id = (row.get("scene_id", "") or "").strip()
    episode_id = (row.get("episode_id", "") or "").strip()
    label = (row.get("label", "") or "").strip()
    key = (dataset, scene_id, episode_id, label)
    seen_keys.add(key)
    dropped = dropped_by_key.get(key)
    summary = summary_by_key.get(key)

    merged = {
        "dataset": dataset,
        "scene_id": scene_id,
        "episode_id": episode_id,
        "label": label,
        "source_metrics": (row.get("source_metrics", "") or "").strip(),
        "initial_result_text": (row.get("result_text", "") or "").strip(),
        "initial_count_steps": (row.get("count_steps", "") or "").strip(),
        "initial_distance_to_goal": (row.get("distance_to_goal", "") or "").strip(),
        "round": str(round_num),
        "status": "pending",
        "exit_code": "",
        "retry_result_text": "",
        "retry_success": "",
        "retry_count_steps": "",
        "retry_distance_to_goal": "",
        "retry_episode_id": "",
        "retry_label": "",
        "drop_reason": "",
    }

    if dropped is not None:
        merged["status"] = "dropped"
        merged["drop_reason"] = (dropped.get("drop_reason", "") or "").strip()
    elif summary is not None:
        merged["exit_code"] = (summary.get("exit_code", "") or "").strip()
        merged["retry_result_text"] = (summary.get("result_text", "") or "").strip()
        merged["retry_success"] = (summary.get("success", "") or "").strip()
        merged["retry_count_steps"] = (summary.get("count_steps", "") or "").strip()
        merged["retry_distance_to_goal"] = (summary.get("distance_to_goal", "") or "").strip()
        merged["retry_episode_id"] = (summary.get("episode_id", "") or "").strip()
        merged["retry_label"] = (summary.get("label", "") or "").strip()
        success_raw = merged["retry_success"].lower()
        if success_raw in {"1", "1.0", "true"}:
            merged["status"] = "resolved"
        else:
            merged["status"] = "pending"
    else:
        merged["status"] = "pending"
        merged["retry_result_text"] = "missing_result"

    retry_rows.append(merged)
    if merged["status"] == "pending":
        pending_rows.append(
            {
                "dataset": dataset,
                "scene_id": scene_id,
                "episode_id": episode_id,
                "label": label,
                "source_metrics": merged["source_metrics"],
                "result_text": merged["retry_result_text"] or merged["initial_result_text"],
                "count_steps": merged["retry_count_steps"] or merged["initial_count_steps"],
                "distance_to_goal": merged["retry_distance_to_goal"] or merged["initial_distance_to_goal"],
                "last_exit_code": merged["exit_code"],
                "last_round": str(round_num),
            }
        )

for key, dropped in dropped_by_key.items():
    if key in seen_keys:
        continue
    retry_rows.append(
        {
            "dataset": (dropped.get("dataset", "") or "").strip(),
            "scene_id": (dropped.get("scene_id", "") or "").strip(),
            "episode_id": (dropped.get("episode_id", "") or "").strip(),
            "label": (dropped.get("label", "") or "").strip(),
            "source_metrics": (dropped.get("source_metrics", "") or "").strip(),
            "initial_result_text": (dropped.get("result_text", "") or "").strip(),
            "initial_count_steps": (dropped.get("count_steps", "") or "").strip(),
            "initial_distance_to_goal": (dropped.get("distance_to_goal", "") or "").strip(),
            "round": str(round_num),
            "status": "dropped",
            "exit_code": "",
            "retry_result_text": "",
            "retry_success": "",
            "retry_count_steps": "",
            "retry_distance_to_goal": "",
            "retry_episode_id": "",
            "retry_label": "",
            "drop_reason": (dropped.get("drop_reason", "") or "").strip(),
        }
    )

with retry_summary_csv.open("w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=summary_fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(retry_rows)

with next_pending_csv.open("w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=pending_fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(pending_rows)
PY
}

prev_pending_count=-1
stall_rounds=0
round_num=1

while [ "$round_num" -le "$MAX_ROUNDS" ]; do
  round_tag=$(printf "round_%03d" "$round_num")
  round_dir="${OUTPUT_ROOT}/${round_tag}"
  mkdir -p "$round_dir"

  round_input_csv="${round_dir}/input_cases.csv"
  dropped_csv="${round_dir}/dropped_cases.csv"
  hm_case_csv="${round_dir}/hm3dv1_cases.csv"
  mp_case_csv="${round_dir}/mp3d_cases.csv"
  hm_summary_csv="${round_dir}/hm3dv1_retry_summary.csv"
  mp_summary_csv="${round_dir}/mp3d_retry_summary.csv"
  retry_summary_csv="${round_dir}/retry_summary.csv"
  next_pending_csv="${round_dir}/pending_failed_cases.csv"

  normalize_pending "$PENDING_CSV" "$round_input_csv" "$dropped_csv"
  current_pending_count=$(count_rows "$round_input_csv")
  if [ "$current_pending_count" -eq 0 ]; then
    printf 'dataset,target_scene_id,target_episode_id,target_label,exit_code,result_text,success,count_steps,distance_to_goal,episode_id,label\n' > "$hm_summary_csv"
    printf 'dataset,target_scene_id,target_episode_id,target_label,exit_code,result_text,success,count_steps,distance_to_goal,episode_id,label\n' > "$mp_summary_csv"
    merge_round_results "$round_input_csv" "$dropped_csv" "$hm_summary_csv" "$mp_summary_csv" "$round_num" "$retry_summary_csv" "$next_pending_csv"
    cp "$retry_summary_csv" "$LATEST_SUMMARY_CSV"
    cp "$next_pending_csv" "$PENDING_CSV"
    printf "resolved_all_before_round=%s\n" "$round_tag" > "$HALT_REASON_FILE"
    exit 0
  fi

  split_by_dataset "$round_input_csv" "$hm_case_csv" "$mp_case_csv"
  hm_count=$(count_rows "$hm_case_csv")
  mp_count=$(count_rows "$mp_case_csv")

  hm_pid=""
  mp_pid=""
  if [ "$hm_count" -gt 0 ]; then
    (
      export CASE_TIMEOUT_SEC
      export GROUNDING_DINO_PORT
      export BLIP2_ITM_PORT
      export MOBILE_SAM_PORT
      export YOLO_DETECTOR_PORT
      "$RUN_BATCH" hm3dv1 "$HM_MASTER_PORT" "$HM_CUDA" "${round_dir}/hm3dv1" "$hm_summary_csv" "$hm_case_csv"
    ) &
    hm_pid=$!
  fi
  if [ "$mp_count" -gt 0 ]; then
    (
      export CASE_TIMEOUT_SEC
      export GROUNDING_DINO_PORT
      export BLIP2_ITM_PORT
      export MOBILE_SAM_PORT
      export YOLO_DETECTOR_PORT
      "$RUN_BATCH" mp3d "$MP_MASTER_PORT" "$MP_CUDA" "${round_dir}/mp3d" "$mp_summary_csv" "$mp_case_csv"
    ) &
    mp_pid=$!
  fi

  hm_rc=0
  mp_rc=0
  if [ -n "$hm_pid" ]; then
    set +e
    wait "$hm_pid"
    hm_rc=$?
    set -e
  fi
  if [ -n "$mp_pid" ]; then
    set +e
    wait "$mp_pid"
    mp_rc=$?
    set -e
  fi

  if [ "$hm_count" -eq 0 ] && [ ! -f "$hm_summary_csv" ]; then
    printf 'dataset,target_scene_id,target_episode_id,target_label,exit_code,result_text,success,count_steps,distance_to_goal,episode_id,label\n' > "$hm_summary_csv"
  fi
  if [ "$mp_count" -eq 0 ] && [ ! -f "$mp_summary_csv" ]; then
    printf 'dataset,target_scene_id,target_episode_id,target_label,exit_code,result_text,success,count_steps,distance_to_goal,episode_id,label\n' > "$mp_summary_csv"
  fi

  merge_round_results "$round_input_csv" "$dropped_csv" "$hm_summary_csv" "$mp_summary_csv" "$round_num" "$retry_summary_csv" "$next_pending_csv"
  cp "$retry_summary_csv" "$LATEST_SUMMARY_CSV"
  cp "$next_pending_csv" "$PENDING_CSV"

  next_pending_count=$(count_rows "$next_pending_csv")
  printf "round=%s\nhm_cases=%s\nmp_cases=%s\nhm_rc=%s\nmp_rc=%s\npending_before=%s\npending_after=%s\n" \
    "$round_tag" "$hm_count" "$mp_count" "$hm_rc" "$mp_rc" "$current_pending_count" "$next_pending_count" \
    > "${round_dir}/round_meta.txt"

  if [ "$next_pending_count" -eq 0 ]; then
    printf "resolved_all_in_round=%s\n" "$round_tag" > "$HALT_REASON_FILE"
    exit 0
  fi

  if [ "$prev_pending_count" -ge 0 ] && [ "$next_pending_count" -ge "$prev_pending_count" ]; then
    stall_rounds=$((stall_rounds + 1))
  else
    stall_rounds=0
  fi

  if [ "$stall_rounds" -ge "$STALL_ROUNDS_LIMIT" ]; then
    printf "halt_reason=stall_limit_reached\nround=%s\npending_after=%s\n" "$round_tag" "$next_pending_count" > "$HALT_REASON_FILE"
    exit 2
  fi

  prev_pending_count="$next_pending_count"
  round_num=$((round_num + 1))
done

printf "halt_reason=max_rounds_reached\nrounds=%s\npending_after=%s\n" "$MAX_ROUNDS" "$(count_rows "$PENDING_CSV")" > "$HALT_REASON_FILE"
exit 3
