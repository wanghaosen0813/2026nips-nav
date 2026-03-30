#!/usr/bin/env python3
import argparse
import csv
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


EXCLUDED_RESULT_TEXTS = {
    "infeasible",
    "missing_scene_asset",
}

DEFAULT_KNOWN_ANOMALY_PATHS = [
    Path("debug_lists/known_data_anomaly_cases.csv"),
    Path("debug_lists/known_bad_cases.csv"),
]


CaseKey = Tuple[str, str, str, str]


def _normalize_text(value: object) -> str:
    return str(value or "").strip()


def _normalize_success(value: object) -> bool:
    raw = _normalize_text(value).lower()
    return raw in {"1", "1.0", "true"}


def _load_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _resolve_known_anomaly_paths(explicit_paths: Sequence[str]) -> List[Path]:
    resolved: List[Path] = []
    seen = set()
    for candidate in list(explicit_paths) + [str(path) for path in DEFAULT_KNOWN_ANOMALY_PATHS]:
        if not candidate:
            continue
        path = Path(candidate)
        if not path.is_absolute():
            path = Path.cwd() / path
        if path.exists() and path not in seen:
            resolved.append(path)
            seen.add(path)
    env_paths = _normalize_text(os.environ.get("ACTIONABLE_FAILED_KNOWN_BAD_CSVS", ""))
    if env_paths:
        for candidate in env_paths.split(os.pathsep):
            candidate = candidate.strip()
            if not candidate:
                continue
            path = Path(candidate)
            if not path.is_absolute():
                path = Path.cwd() / path
            if path.exists() and path not in seen:
                resolved.append(path)
                seen.add(path)
    return resolved


def _load_known_anomaly_keys(dataset_name: str, anomaly_paths: Iterable[Path]) -> Dict[CaseKey, str]:
    known_bad: Dict[CaseKey, str] = {}
    for path in anomaly_paths:
        rows = _load_csv_rows(path)
        for row in rows:
            scene_id = _normalize_text(row.get("scene_id"))
            episode_id = _normalize_text(row.get("episode_id"))
            label = _normalize_text(row.get("label"))
            if not scene_id or not episode_id or not label:
                continue
            dataset = _normalize_text(row.get("dataset")) or dataset_name
            reason = _normalize_text(row.get("reason")) or f"known_anomaly:{path.name}"
            known_bad[(dataset, scene_id, episode_id, label)] = reason
    return known_bad


def export_actionable_failed_cases(
    dataset_name: str,
    metrics_path: Path,
    output_csv: Path,
    known_bad_paths: Sequence[str],
) -> Dict[str, int]:
    rows = _load_csv_rows(metrics_path)
    known_bad = _load_known_anomaly_keys(dataset_name, _resolve_known_anomaly_paths(known_bad_paths))

    latest_rows: Dict[CaseKey, Dict[str, str]] = {}
    latest_index: Dict[CaseKey, int] = {}
    skipped_success = 0
    skipped_result = 0
    skipped_known_bad = 0
    skipped_missing_key = 0

    for idx, row in enumerate(rows):
        if _normalize_success(row.get("success")):
            skipped_success += 1
            continue

        scene_id = _normalize_text(row.get("scene_id"))
        episode_id = _normalize_text(row.get("episode_id"))
        label = _normalize_text(row.get("label"))
        result_text = _normalize_text(row.get("result_text"))

        if not scene_id or not episode_id or not label:
            skipped_missing_key += 1
            continue
        if result_text in EXCLUDED_RESULT_TEXTS:
            skipped_result += 1
            continue

        key = (dataset_name, scene_id, episode_id, label)
        if key in known_bad:
            skipped_known_bad += 1
            continue

        latest_rows[key] = {
            "dataset": dataset_name,
            "scene_id": scene_id,
            "episode_id": episode_id,
            "label": label,
            "source_metrics": str(metrics_path),
            "result_text": result_text,
            "count_steps": _normalize_text(row.get("count_steps")),
            "distance_to_goal": _normalize_text(row.get("distance_to_goal")),
        }
        latest_index[key] = idx

    ordered = sorted(latest_rows.items(), key=lambda item: latest_index[item[0]])
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "dataset",
                "scene_id",
                "episode_id",
                "label",
                "source_metrics",
                "result_text",
                "count_steps",
                "distance_to_goal",
            ],
            lineterminator="\n",
        )
        writer.writeheader()
        for _, row in ordered:
            writer.writerow(row)

    return {
        "episodes_finished": len(rows),
        "actionable_failed_cases": len(ordered),
        "skipped_success": skipped_success,
        "skipped_result": skipped_result,
        "skipped_known_bad": skipped_known_bad,
        "skipped_missing_key": skipped_missing_key,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export actionable failed cases from episode_metrics.csv using scene+episode+label keys."
    )
    parser.add_argument("--dataset_name", required=True, help="Dataset label, e.g. hm3dv1 or mp3d.")
    parser.add_argument("--metrics", required=True, help="Path to episode_metrics.csv.")
    parser.add_argument("--output_csv", required=True, help="Output actionable_failed_cases.csv path.")
    parser.add_argument(
        "--known_bad_csv",
        action="append",
        default=[],
        help="Optional CSV with dataset/scene_id/episode_id/label rows to exclude as known anomalies.",
    )
    args = parser.parse_args()

    metrics_path = Path(args.metrics).resolve()
    output_csv = Path(args.output_csv).resolve()
    stats = export_actionable_failed_cases(
        dataset_name=args.dataset_name,
        metrics_path=metrics_path,
        output_csv=output_csv,
        known_bad_paths=args.known_bad_csv,
    )

    print(f"dataset={args.dataset_name}")
    print(f"metrics={metrics_path}")
    print(f"output_csv={output_csv}")
    for key, value in stats.items():
        print(f"{key}={value}")


if __name__ == "__main__":
    main()
