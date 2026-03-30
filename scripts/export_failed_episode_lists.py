#!/usr/bin/env python3
import argparse
import csv
from collections import Counter
from pathlib import Path


def load_rows(metrics_path: Path):
    with metrics_path.open(newline="") as f:
        return list(csv.DictReader(f))


def is_success(row):
    raw = str(row.get("success", "0") or "0").strip().lower()
    return raw in {"1", "1.0", "true"}


def export_failed_lists(dataset_name: str, metrics_path: Path, output_dir: Path):
    rows = load_rows(metrics_path)
    failed = []
    for idx, row in enumerate(rows):
        if is_success(row):
            continue
        failed.append(
            {
                "test_epi_num": idx,
                "scene_id": row.get("scene_id", ""),
                "episode_id": row.get("episode_id", ""),
                "label": row.get("label", ""),
                "result_text": row.get("result_text", ""),
                "count_steps": row.get("count_steps", ""),
                "distance_to_goal": row.get("distance_to_goal", ""),
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    index_path = output_dir / f"{dataset_name}_failed_test_epi_num.txt"
    detail_path = output_dir / f"{dataset_name}_failed_episodes.csv"
    summary_path = output_dir / f"{dataset_name}_failed_summary.txt"

    index_path.write_text("".join(f"{row['test_epi_num']}\n" for row in failed))

    with detail_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "test_epi_num",
                "scene_id",
                "episode_id",
                "label",
                "result_text",
                "count_steps",
                "distance_to_goal",
            ],
        )
        writer.writeheader()
        writer.writerows(failed)

    counts = Counter(row["result_text"] for row in failed)
    summary_lines = [
        f"dataset: {dataset_name}",
        f"metrics_path: {metrics_path}",
        f"episodes_finished: {len(rows)}",
        f"failed_episodes: {len(failed)}",
        f"success_episodes: {len(rows) - len(failed)}",
        "failed_breakdown:",
    ]
    for key, value in sorted(counts.items()):
        summary_lines.append(f"  {key}: {value}")
    summary_lines.append("")
    summary_lines.append(f"index_list: {index_path}")
    summary_lines.append(f"detail_csv: {detail_path}")
    summary_path.write_text("\n".join(summary_lines) + "\n")

    return {
        "dataset": dataset_name,
        "episodes_finished": len(rows),
        "failed_episodes": len(failed),
        "index_path": index_path,
        "detail_path": detail_path,
        "summary_path": summary_path,
        "counts": counts,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Export failed-episode lists from episode_metrics.csv for direct debug reruns."
    )
    parser.add_argument("--dataset_name", required=True, help="Short dataset label, e.g. hm3dv2 or mp3d")
    parser.add_argument("--metrics", required=True, help="Path to episode_metrics.csv")
    parser.add_argument("--output_dir", required=True, help="Directory for exported lists")
    args = parser.parse_args()

    result = export_failed_lists(
        args.dataset_name,
        Path(args.metrics).resolve(),
        Path(args.output_dir).resolve(),
    )

    print(f"dataset={result['dataset']}")
    print(f"episodes_finished={result['episodes_finished']}")
    print(f"failed_episodes={result['failed_episodes']}")
    print(f"index_list={result['index_path']}")
    print(f"detail_csv={result['detail_path']}")
    print(f"summary={result['summary_path']}")
    for key, value in sorted(result["counts"].items()):
        print(f"{key}={value}")


if __name__ == "__main__":
    main()
