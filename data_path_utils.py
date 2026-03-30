import gzip
import json
from pathlib import Path
from typing import Dict

from omegaconf import open_dict


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = PROJECT_ROOT / "data"
RUNTIME_ROOT = DATA_ROOT / ".apexnav_runtime"


def _detect_dataset_name(cfg) -> str:
    data_path = str(cfg.habitat.dataset.data_path)
    if "hm3d/v1" in data_path:
        return "hm3dv1"
    if "hm3d/v2" in data_path:
        return "hm3dv2"
    if "mp3d/v1" in data_path:
        return "mp3d"
    return "unknown"


def _prefix_scene_dataset_paths(node, prefix: str):
    if isinstance(node, dict):
        updated = {}
        for key, value in node.items():
            if key == "paths" and isinstance(value, dict):
                prefixed = {}
                for ext, patterns in value.items():
                    prefixed[ext] = [
                        pattern if pattern.startswith(prefix) else f"{prefix}{pattern}"
                        for pattern in patterns
                    ]
                updated[key] = prefixed
            else:
                updated[key] = _prefix_scene_dataset_paths(value, prefix)
        return updated
    if isinstance(node, list):
        return [_prefix_scene_dataset_paths(item, prefix) for item in node]
    return node


def _ensure_hm3d_root_scene_configs() -> Path:
    hm3d_root = DATA_ROOT / "scene_datasets" / "hm3d"
    hm3d_val = hm3d_root / "val"

    annotated_src = hm3d_val / "hm3d_annotated_val_basis.scene_dataset_config.json"
    annotated_dst = hm3d_root / "hm3d_annotated_basis.scene_dataset_config.json"
    plain_src = hm3d_val / "hm3d_val_basis.scene_dataset_config.json"
    plain_dst = hm3d_root / "hm3d_basis.scene_dataset_config.json"

    if annotated_src.exists() and not annotated_dst.exists():
        annotated_cfg = json.loads(annotated_src.read_text())
        annotated_cfg = _prefix_scene_dataset_paths(annotated_cfg, "val/")
        annotated_dst.write_text(json.dumps(annotated_cfg, indent=2) + "\n")

    if plain_src.exists() and not plain_dst.exists():
        plain_cfg = json.loads(plain_src.read_text())
        plain_cfg = _prefix_scene_dataset_paths(plain_cfg, "val/")
        plain_dst.write_text(json.dumps(plain_cfg, indent=2) + "\n")

    return annotated_dst if annotated_dst.exists() else annotated_src


def _rewrite_scene_ids(data: dict, replacements: Dict[str, str]) -> dict:
    for episode in data.get("episodes", []):
        scene_id = episode.get("scene_id")
        if not isinstance(scene_id, str):
            continue
        for old, new in replacements.items():
            if scene_id.startswith(old):
                episode["scene_id"] = new + scene_id[len(old) :]
                break
    return data


def _ensure_runtime_dataset_bundle(dataset_root: Path, replacements: Dict[str, str]) -> Path:
    rel_root = dataset_root.relative_to(DATA_ROOT)
    runtime_root = RUNTIME_ROOT / rel_root
    runtime_root.mkdir(parents=True, exist_ok=True)

    src_main = dataset_root / "val.json.gz"
    dst_main = runtime_root / "val.json.gz"
    src_content = dataset_root / "content"
    dst_content = runtime_root / "content"
    dst_content.mkdir(parents=True, exist_ok=True)

    for src_file, dst_file in [(src_main, dst_main)]:
        if src_file.exists():
            with gzip.open(src_file, "rt", encoding="utf-8") as f:
                data = json.load(f)
            data = _rewrite_scene_ids(data, replacements)
            with gzip.open(dst_file, "wt", encoding="utf-8") as f:
                json.dump(data, f)

    if src_content.exists():
        for src_file in src_content.glob("*.json.gz"):
            dst_file = dst_content / src_file.name
            with gzip.open(src_file, "rt", encoding="utf-8") as f:
                data = json.load(f)
            data = _rewrite_scene_ids(data, replacements)
            with gzip.open(dst_file, "wt", encoding="utf-8") as f:
                json.dump(data, f)

    return dst_main


def adapt_habitat_data_layout(cfg):
    dataset_name = _detect_dataset_name(cfg)
    with open_dict(cfg):
        if dataset_name in {"hm3dv1", "hm3dv2"}:
            scene_dataset_cfg = _ensure_hm3d_root_scene_configs()
            cfg.habitat.simulator.scene_dataset = str(scene_dataset_cfg)

        if dataset_name == "hm3dv2":
            runtime_data_path = _ensure_runtime_dataset_bundle(
                DATA_ROOT / "datasets" / "objectnav" / "hm3d" / "v2" / "val",
                {"hm3d_v0.2/": "hm3d/"},
            )
            cfg.habitat.dataset.data_path = str(runtime_data_path)

        if dataset_name == "mp3d":
            runtime_data_path = _ensure_runtime_dataset_bundle(
                DATA_ROOT / "datasets" / "objectnav" / "mp3d" / "v1" / "val",
                {"mp3d/": "mp3d_for_habitat/"},
            )
            cfg.habitat.dataset.data_path = str(runtime_data_path)

    return cfg
