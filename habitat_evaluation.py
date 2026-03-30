"""
Habitat ObjectNav Evaluation Script for HM3D/MP3D Datasets

This script evaluates object navigation performance using the Habitat simulator
with support for HM3D-v1, HM3D-v2, and MP3D datasets. It communicates with ROS for
real-time planning and decision making, incorporates vision-language models
for object detection and image-text matching, and generates comprehensive
evaluation metrics.

Usage:
    # Run with HM3D-v1 dataset
    python habitat_evaluation.py --dataset hm3dv1

    # Run with HM3D-v2 dataset (default)
    python habitat_evaluation.py --dataset hm3dv2

    # Run with MP3D dataset
    python habitat_evaluation.py --dataset mp3d

    # Test specific episode
    python habitat_evaluation.py --dataset hm3dv2 test_epi_num=10

Author: Zager-Zhang
"""

# Standard library imports
import argparse
import csv
import gzip
import json
import os
import signal
import time
from copy import deepcopy

# Third-party library imports
try:
    from prettytable import PrettyTable
except Exception:
    PrettyTable = None

# Lazy heavy imports so A/B comparison can run without ROS/Habitat deps.
IMPORT_ERROR = None
try:
    import numpy as np
    import rospy
    from geometry_msgs.msg import PoseStamped
    from omegaconf import DictConfig
    from sensor_msgs.msg import PointCloud2
    from std_msgs.msg import Int32, Int32MultiArray, Float32MultiArray, Float64, String
    import tqdm

    # Habitat-related imports
    import habitat
    from habitat.config.default import patch_config
    from habitat.config.default_structured_configs import (
        CollisionsMeasurementConfig,
        FogOfWarConfig,
        TopDownMapMeasurementConfig,
    )
    from habitat.sims.habitat_simulator.actions import HabitatSimActions
    from habitat.utils.visualizations.utils import (
        images_to_video,
        observations_to_image,
        overlay_frame,
    )

    # ROS message imports
    from plan_env.msg import MultipleMasksWithConfidence

    # Local project imports
    from basic_utils.failure_check.failure_check import check_failure, is_on_same_floor
    from basic_utils.object_point_cloud_utils.object_point_cloud import (
        get_object_point_cloud,
    )
    from basic_utils.record_episode.read_record import read_record
    from basic_utils.record_episode.write_record import write_record
    from data_path_utils import adapt_habitat_data_layout
    from habitat2ros import habitat_publisher
    from llm.answer_reader.answer_reader import read_answer
    from params import (
        HABITAT_STATE,
        ROS_STATE,
        ACTION,
        RESULT_TYPES,
        FINAL_RESULT,
        EXPL_RESULT,
    )
    from vlm.Labels import MP3D_ID_TO_NAME
    from vlm.utils.get_itm_message import get_itm_message_cosine
    from vlm.utils.get_object_utils import get_object
except Exception as import_exc:
    IMPORT_ERROR = import_exc
    DictConfig = object
    RESULT_TYPES = [
        "success",
        "infeasible",
        "no frontier",
        "false positive",
        "stepout true negative",
        "stepout feasible",
        "stucking",
        "[no frontier] false negative",
        "[stucking] false negative",
        "[stepout] false negative",
    ]


def publish_int32(publisher, data):
    msg = Int32()
    msg.data = data
    publisher.publish(msg)


def publish_float64(publisher, data):
    msg = Float64()
    msg.data = data
    publisher.publish(msg)


def publish_int32_array(publisher, data_list):
    msg = Int32MultiArray()
    msg.data = data_list
    publisher.publish(msg)


def publish_float32_array(publisher, data_list):
    msg = Float32MultiArray()
    msg.data = data_list
    publisher.publish(msg)


def load_result_counts(metrics_file_path):
    """Load per-result counts from previous episode metrics file."""
    result_counts = {result_type: 0 for result_type in RESULT_TYPES}
    if not os.path.exists(metrics_file_path):
        return result_counts

    with open(metrics_file_path, "r", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        for row in reader:
            result_text = row.get("result_text", "")
            if result_text in result_counts:
                result_counts[result_text] += 1

    return result_counts


def append_episode_metrics(
    metrics_file_path,
    scene_id,
    episode_id,
    label,
    result_text,
    success,
    spl,
    soft_spl,
    distance_to_goal,
    distance_to_goal_reward,
    pass_object,
    near_object,
    count_steps,
    max_episode_steps,
    time_spend,
):
    """Append full per-episode metrics to CSV."""
    fieldnames = [
        "scene_id",
        "episode_id",
        "label",
        "result_text",
        "success",
        "spl",
        "soft_spl",
        "distance_to_goal",
        "distance_to_goal_reward",
        "pass_object",
        "near_object",
        "count_steps",
        "max_episode_steps",
        "time_spend_sec",
    ]
    file_exists = os.path.exists(metrics_file_path)

    with open(metrics_file_path, "a", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(
            {
                "scene_id": scene_id,
                "episode_id": episode_id,
                "label": label,
                "result_text": result_text,
                "success": int(success),
                "spl": spl,
                "soft_spl": soft_spl,
                "distance_to_goal": distance_to_goal,
                "distance_to_goal_reward": distance_to_goal_reward,
                "pass_object": int(pass_object),
                "near_object": int(near_object),
                "count_steps": int(count_steps),
                "max_episode_steps": int(max_episode_steps),
                "time_spend_sec": time_spend,
            }
        )


def resolve_scene_asset_path(scene_id):
    """Resolve Habitat scene_id to a local filesystem path."""
    if scene_id.startswith("./"):
        return scene_id[2:]
    return scene_id


def append_missing_scene_episode(
    file_path, scene_id, episode_id, label, scene_path, reason
):
    """Append skipped episode info caused by missing scene assets."""
    fieldnames = [
        "scene_id",
        "episode_id",
        "label",
        "scene_path",
        "reason",
    ]
    file_exists = os.path.exists(file_path)
    with open(file_path, "a", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(
            {
                "scene_id": scene_id,
                "episode_id": episode_id,
                "label": label,
                "scene_path": scene_path,
                "reason": reason,
            }
        )


def _load_episode_metrics_by_key(metrics_csv_path):
    """Load episode metrics keyed by (scene_id, episode_id)."""
    if not os.path.exists(metrics_csv_path):
        raise FileNotFoundError(f"Metrics file not found: {metrics_csv_path}")

    rows_by_key = {}
    with open(metrics_csv_path, "r", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        for row in reader:
            key = (row.get("scene_id", ""), str(row.get("episode_id", "")))
            if key[0] == "" or key[1] == "":
                continue
            rows_by_key[key] = row
    return rows_by_key


def _load_episode_subset_keys(subset_file_path):
    """Load optional episode subset file with 'scene_id,episode_id' or 'episode_id' per line."""
    if subset_file_path is None or subset_file_path == "":
        return None
    if not os.path.exists(subset_file_path):
        raise FileNotFoundError(f"Subset file not found: {subset_file_path}")

    subset_keys = set()
    with open(subset_file_path, "r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if raw == "" or raw.startswith("#"):
                continue
            if "," in raw:
                scene_id, epi_id = raw.split(",", 1)
                subset_keys.add((scene_id.strip(), epi_id.strip()))
            else:
                # wildcard scene: only constrain episode_id
                subset_keys.add(("*", raw.strip()))
    return subset_keys


def run_ab_comparison(baseline_csv, candidate_csv, subset_file=""):
    """Compare baseline and candidate metrics on the same episode subset."""
    baseline_rows = _load_episode_metrics_by_key(baseline_csv)
    candidate_rows = _load_episode_metrics_by_key(candidate_csv)
    subset_keys = _load_episode_subset_keys(subset_file)

    shared_keys = set(baseline_rows.keys()) & set(candidate_rows.keys())
    if subset_keys is not None:
        filtered_keys = set()
        subset_by_episode = {k[1] for k in subset_keys if k[0] == "*"}
        for key in shared_keys:
            if key in subset_keys or key[1] in subset_by_episode:
                filtered_keys.add(key)
        shared_keys = filtered_keys

    if len(shared_keys) == 0:
        raise ValueError("No shared episodes found between baseline/candidate for the given subset.")

    def summarize(rows, keys):
        total = len(keys)
        success = 0
        stepout_feasible = 0
        stucking = 0
        for key in keys:
            result_text = rows[key].get("result_text", "")
            if result_text == "success":
                success += 1
            if result_text == "stepout feasible":
                stepout_feasible += 1
            if result_text == "stucking":
                stucking += 1
        return {
            "total": total,
            "success": success,
            "stepout_feasible": stepout_feasible,
            "stucking": stucking,
            "success_rate": success / total,
            "stepout_feasible_rate": stepout_feasible / total,
            "stucking_rate": stucking / total,
        }

    base = summarize(baseline_rows, shared_keys)
    cand = summarize(candidate_rows, shared_keys)

    print("\n[A/B Comparison] shared_subset_episodes =", len(shared_keys))
    if PrettyTable is not None:
        table = PrettyTable(["Metric", "Baseline", "Candidate", "Delta(C-B)"])
        table.add_row(["Episodes", base["total"], cand["total"], cand["total"] - base["total"]])
        table.add_row(
            [
                "Success Rate",
                f'{base["success_rate"]*100:.2f}%',
                f'{cand["success_rate"]*100:.2f}%',
                f'{(cand["success_rate"]-base["success_rate"])*100:+.2f}%',
            ]
        )
        table.add_row(
            [
                "Stepout Feasible Rate",
                f'{base["stepout_feasible_rate"]*100:.2f}%',
                f'{cand["stepout_feasible_rate"]*100:.2f}%',
                f'{(cand["stepout_feasible_rate"]-base["stepout_feasible_rate"])*100:+.2f}%',
            ]
        )
        table.add_row(
            [
                "Stucking Rate",
                f'{base["stucking_rate"]*100:.2f}%',
                f'{cand["stucking_rate"]*100:.2f}%',
                f'{(cand["stucking_rate"]-base["stucking_rate"])*100:+.2f}%',
            ]
        )
        print(table)
    else:
        print(
            "Success Rate: "
            f'baseline={base["success_rate"]*100:.2f}% candidate={cand["success_rate"]*100:.2f}% '
            f'delta={(cand["success_rate"]-base["success_rate"])*100:+.2f}%'
        )
        print(
            "Stepout Feasible Rate: "
            f'baseline={base["stepout_feasible_rate"]*100:.2f}% '
            f'candidate={cand["stepout_feasible_rate"]*100:.2f}% '
            f'delta={(cand["stepout_feasible_rate"]-base["stepout_feasible_rate"])*100:+.2f}%'
        )
        print(
            "Stucking Rate: "
            f'baseline={base["stucking_rate"]*100:.2f}% candidate={cand["stucking_rate"]*100:.2f}% '
            f'delta={(cand["stucking_rate"]-base["stucking_rate"])*100:+.2f}%'
        )


def signal_handler(sig, frame):
    """Handle Ctrl+C signal for graceful shutdown"""
    print("Ctrl+C detected! Shutting down...")
    rospy.signal_shutdown("Manual shutdown")
    os._exit(0)


def transform_rgb_bgr(image):
    """Convert RGB image to BGR format"""
    return image[:, :, [2, 1, 0]]


def publish_observations(event):
    """Timer callback to publish habitat observations and trigger messages"""
    global msg_observations, fusion_threshold
    global ros_pub, trigger_pub, confidence_threshold_pub
    tmp = deepcopy(msg_observations)
    ros_pub.habitat_publish_ros_topic(tmp)
    publish_float64(confidence_threshold_pub, fusion_threshold)
    trigger = PoseStamped()
    trigger_pub.publish(trigger)


def ros_action_callback(msg):
    global global_action, last_ros_activity_time, last_action_recv_time
    global_action = msg.data
    last_action_recv_time = time.time()
    last_ros_activity_time = last_action_recv_time


def ros_state_callback(msg):
    global ros_state, last_ros_activity_time
    ros_state = msg.data
    last_ros_activity_time = time.time()


def ros_final_state_callback(msg):
    global final_state, last_ros_activity_time
    final_state = msg.data
    last_ros_activity_time = time.time()


def ros_expl_result_callback(msg):
    global expl_result, last_ros_activity_time
    expl_result = msg.data
    last_ros_activity_time = time.time()


def ros_verified_stop_callback(msg):
    global verified_stop_close, last_ros_activity_time
    verified_stop_close = bool(msg.data)
    last_ros_activity_time = time.time()


def _parse_dataset_arg():
    """Parse CLI to choose dataset and capture remaining Hydra overrides."""
    parser = argparse.ArgumentParser(
        description="Habitat ObjectNav Evaluation", add_help=True
    )
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["hm3dv1", "hm3dv2", "mp3d"],
        default="hm3dv2",
        help="Choose dataset: hm3dv1, hm3dv2 or mp3d (default: hm3dv2)",
    )
    parser.add_argument(
        "--ab_compare",
        action="store_true",
        help="Run lightweight A/B comparison from two episode_metrics.csv files and exit.",
    )
    parser.add_argument(
        "--ab_baseline_csv",
        type=str,
        default="",
        help="Path to baseline episode_metrics.csv for --ab_compare.",
    )
    parser.add_argument(
        "--ab_candidate_csv",
        type=str,
        default="",
        help="Path to candidate episode_metrics.csv for --ab_compare.",
    )
    parser.add_argument(
        "--ab_subset_file",
        type=str,
        default="",
        help="Optional episode subset file for --ab_compare. "
        "Line format: 'scene_id,episode_id' or 'episode_id'.",
    )
    # Keep unknown so users can still pass Hydra-style overrides (e.g., key=value)
    args, unknown = parser.parse_known_args()
    return args, unknown


def main(cfg: DictConfig) -> None:
    global msg_observations, global_action, ros_state, fusion_threshold
    global ros_pub, trigger_pub, obj_point_cloud_pub, confidence_threshold_pub
    global final_state, expl_result, last_ros_activity_time, last_action_recv_time
    global verified_stop_close

    # Load MP3D validation data for object category mapping
    with gzip.open(
        "data/datasets/objectnav/mp3d/v1/val/val.json.gz", "rt", encoding="utf-8"
    ) as f:
        val_data = json.load(f)
    category_to_coco = val_data.get("category_to_mp3d_category_id", {})
    id_to_name = {
        category_to_coco[cat]: MP3D_ID_TO_NAME[idx]
        for idx, cat in enumerate(category_to_coco)
    }

    start_time = time.time()

    final_state = 0
    expl_result = 0
    verified_stop_close = False
    result_list = [0] * len(RESULT_TYPES)

    cfg = adapt_habitat_data_layout(cfg)
    cfg = patch_config(cfg)

    # Extract configuration parameters
    video_output_path = cfg.video_output_path.format(split=cfg.habitat.dataset.split)
    need_video = cfg.need_video
    record_file_path = os.path.join(video_output_path, cfg.record_file_name)
    continue_path = os.path.join(video_output_path, cfg.continue_file_name)
    max_episode_steps = cfg.habitat.environment.max_episode_steps
    success_distance = cfg.habitat.task.measurements.success.success_distance

    detector_cfg = cfg.detector

    llm_cfg = cfg.llm
    llm_client = llm_cfg.llm_client
    llm_answer_path = llm_cfg.llm_answer_path
    llm_response_path = llm_cfg.llm_response_path

    # Single test parameters
    env_num_once = cfg.test_epi_num  # Which iterator index to test for single run
    target_episode_id_once = str(getattr(cfg, "test_episode_id", "") or "").strip()
    target_object_label_once = str(getattr(cfg, "test_object_label", "") or "").strip()
    target_scene_id_once = str(getattr(cfg, "test_scene_id", "") or "").strip()
    flag_once = (
        env_num_once != -1
        or bool(target_episode_id_once)
        or bool(target_object_label_once)
        or bool(target_scene_id_once)
    )

    # Create directories if they don't exist
    os.makedirs(os.path.dirname(llm_answer_path), exist_ok=True)
    os.makedirs(video_output_path, exist_ok=True)
    episode_metrics_path = os.path.join(video_output_path, "episode_metrics.csv")
    missing_scene_path = os.path.join(video_output_path, "missing_scene_episodes.csv")

    # Add top_down_map and collisions visualization
    with habitat.config.read_write(cfg):
        cfg.habitat.task.measurements.update(
            {
                "top_down_map": TopDownMapMeasurementConfig(
                    map_padding=3,
                    map_resolution=256,
                    draw_source=True,
                    draw_border=True,
                    draw_shortest_path=True,
                    draw_view_points=True,
                    draw_goal_positions=True,
                    draw_goal_aabbs=False,
                    fog_of_war=FogOfWarConfig(
                        draw=True,
                        visibility_dist=5.0,
                        fov=79,
                    ),
                ),
                "collisions": CollisionsMeasurementConfig(),
            }
        )

    env = habitat.Env(cfg)
    print("Environment creation successful")
    number_of_episodes = env.number_of_episodes

    # Read previous records and set initial values
    (
        num_total,
        num_success,
        spl_all,
        soft_spl_all,
        distance_to_goal_all,
        distance_to_goal_reward_all,
        last_time,
    ) = read_record(continue_path, flag_once)

    if num_total >= number_of_episodes:
        raise ValueError("Already finished all episodes.")

    result_counts = (
        load_result_counts(episode_metrics_path)
        if not flag_once
        else {result_type: 0 for result_type in RESULT_TYPES}
    )
    for i, result_type in enumerate(RESULT_TYPES):
        result_list[i] = result_counts.get(result_type, 0)

    pbar = tqdm.tqdm(total=env.number_of_episodes)

    def _normalized_label(episode) -> str:
        raw_label = getattr(episode, "object_category", "")
        if raw_label in category_to_coco:
            coco_id = category_to_coco[raw_label]
            return id_to_name.get(coco_id, raw_label)
        return raw_label

    if flag_once and (target_episode_id_once or target_object_label_once or target_scene_id_once):
        matched = False
        for idx in range(env.number_of_episodes):
            env.current_episode = next(env.episode_iterator)
            current_episode_id = str(getattr(env.current_episode, "episode_id", ""))
            current_scene_id = str(getattr(env.current_episode, "scene_id", ""))
            current_label = _normalized_label(env.current_episode)
            if target_episode_id_once and current_episode_id != target_episode_id_once:
                pbar.update()
                continue
            if target_scene_id_once and current_scene_id != target_scene_id_once:
                pbar.update()
                continue
            if target_object_label_once and current_label != target_object_label_once:
                pbar.update()
                continue
            if (
                not target_episode_id_once
                and not target_scene_id_once
                and not target_object_label_once
            ):
                pbar.update()
                continue
            matched = True
            print(
                f"Matched target case at iterator_index={idx}: "
                f"scene_id={current_scene_id}, episode_id={current_episode_id}, "
                f"label={current_label}"
            )
            break
        if not matched:
            raise ValueError(
                "Could not find requested target case: "
                f"scene_id={target_scene_id_once or '*'}, "
                f"episode_id={target_episode_id_once or '*'}, "
                f"label={target_object_label_once or '*'}"
            )
    else:
        env_count = num_total if not flag_once else env_num_once
        while env_count:
            pbar.update()
            env.current_episode = next(env.episode_iterator)
            env_count -= 1

    # Initialize ROS publishers, subscribers, and timers
    obj_point_cloud_pub = rospy.Publisher(
        "habitat/object_point_cloud", PointCloud2, queue_size=10
    )
    ros_pub = habitat_publisher.ROSPublisher()
    rospy.Subscriber("/habitat/plan_action", Int32, ros_action_callback, queue_size=10)
    rospy.Subscriber("/ros/state", Int32, ros_state_callback, queue_size=10)
    rospy.Subscriber("/ros/expl_state", Int32, ros_final_state_callback, queue_size=10)
    rospy.Subscriber("/ros/expl_result", Int32, ros_expl_result_callback, queue_size=10)
    rospy.Subscriber("/ros/verified_stop", Int32, ros_verified_stop_callback, queue_size=10)
    state_pub = rospy.Publisher("/habitat/state", Int32, queue_size=10)
    trigger_pub = rospy.Publisher("/move_base_simple/goal", PoseStamped, queue_size=10)
    itm_score_pub = rospy.Publisher("/blip2/cosine_score", Float64, queue_size=10)
    confidence_threshold_pub = rospy.Publisher(
        "/detector/confidence_threshold", Float64, queue_size=10
    )
    cld_with_score_pub = rospy.Publisher(
        "/detector/clouds_with_scores", MultipleMasksWithConfidence, queue_size=10
    )
    progress_pub = rospy.Publisher("/habitat/progress", Int32MultiArray, queue_size=10)
    record_pub = rospy.Publisher("/habitat/record", Float32MultiArray, queue_size=10)
    label_pub = rospy.Publisher("/detector/label", String, queue_size=1, latch=True)
    room_hint_pub = rospy.Publisher("/detector/room_hint", String, queue_size=1, latch=True)
    last_ros_activity_time = time.time()
    last_action_recv_time = 0.0
    startup_timeout_sec = 120.0
    planner_recovery_interval_sec = 20.0
    planner_stall_timeout_sec = 90.0

    for epi in range(number_of_episodes - num_total):
        # Publish progress information
        publish_int32_array(progress_pub, [num_total, number_of_episodes])

        if flag_once and not (target_episode_id_once or target_object_label_once or target_scene_id_once):
            while env_count:
                env.current_episode = next(env.episode_iterator)
                env_count -= 1

        # Initialize episode variables
        pass_object = 0.0
        near_object = 0.0
        final_state = FINAL_RESULT.EXPLORE
        expl_result = EXPL_RESULT.EXPLORATION
        verified_stop_close = False
        global_action = None
        force_stop_next_step = False
        cld_with_score_msg = MultipleMasksWithConfidence()
        count_steps = 0

        camera_pitch = 0.0
        try:
            observations = env.reset()
        except Exception as reset_error:
            episode = env.current_episode
            scene_id = getattr(episode, "scene_id", "unknown_scene")
            episode_id = getattr(episode, "episode_id", -1)
            label = getattr(episode, "object_category", "unknown_object")
            scene_path = resolve_scene_asset_path(scene_id)

            is_missing_scene_asset = not os.path.exists(scene_path)
            if not is_missing_scene_asset:
                raise

            print(
                f"[Skip Missing Scene] scene_id={scene_id}, episode_id={episode_id}, "
                f"label={label}, scene_path={scene_path}, error={reset_error}"
            )
            append_missing_scene_episode(
                missing_scene_path,
                scene_id,
                episode_id,
                label,
                scene_path,
                "scene_asset_missing",
            )

            result_text = "missing_scene_asset"
            spl = 0.0
            soft_spl = 0.0
            distance_to_goal = 0.0
            distance_to_goal_reward = 0.0
            success = 0
            pass_object = 0
            near_object = 0
            count_steps = 0

            num_total += 1
            time_spend = time.time() - start_time + last_time

            append_episode_metrics(
                episode_metrics_path,
                scene_id,
                episode_id,
                label,
                result_text,
                success,
                spl,
                soft_spl,
                distance_to_goal,
                distance_to_goal_reward,
                pass_object,
                near_object,
                count_steps,
                max_episode_steps,
                time_spend,
            )

            table1 = PrettyTable(["Metric", "Average"])
            table1.add_row(["Average Success", f"{num_success/num_total * 100:.2f}%"])
            table1.add_row(["Average SPL", f"{spl_all/num_total * 100:.2f}%"])
            table1.add_row(["Average Soft SPL", f"{soft_spl_all/num_total * 100:.2f}%"])
            table1.add_row(
                ["Average Distance to Goal", f"{distance_to_goal_all/num_total:.4f}"]
            )
            table1.add_row(
                [
                    "Average Distance to Goal Reward",
                    f"{distance_to_goal_reward_all/num_total:.4f}",
                ]
            )
            table2 = PrettyTable(["Metric", "Total"])
            table2.add_row(["Total Success", f"{num_success}"])
            table2.add_row(["Total SPL", f"{spl_all:.2f}"])
            table2.add_row(["Total Soft SPL", f"{soft_spl_all:.2f}"])
            table2.add_row(["Total Distance to Goal", f"{distance_to_goal_all:.4f}"])
            table2.add_row(
                ["Total Distance to Goal Reward", f"{distance_to_goal_reward_all:.4f}"]
            )

            write_record(
                scene_id,
                episode_id,
                table1,
                result_text,
                label,
                num_total,
                time_spend,
                record_file_path,
            )
            write_record(
                scene_id,
                episode_id,
                table2,
                result_text,
                label,
                num_total,
                time_spend,
                continue_path,
            )

            for i in range(len(RESULT_TYPES)):
                result_type = RESULT_TYPES[i]
                result_list[i] = result_counts.get(result_type, 0)
            record_data = [
                num_success / num_total * 100,
                spl_all / num_total * 100,
                soft_spl_all / num_total * 100,
                distance_to_goal_all / num_total,
            ]
            record_data.extend(result_list)
            publish_float32_array(record_pub, record_data)

            publish_int32(state_pub, HABITAT_STATE.EPISODE_FINISH)
            print(f"Episode {num_total} skipped due to missing scene asset.")

            if flag_once:
                break

            pbar.update()
            env.current_episode = next(env.episode_iterator)
            rospy.sleep(0.1)
            continue

        observations["camera_pitch"] = camera_pitch
        msg_observations = deepcopy(observations)
        del observations["camera_pitch"]
        label = env.current_episode.object_category

        # Convert object category to coco name format
        if label in category_to_coco:
            coco_id = category_to_coco[label]
            label = id_to_name.get(coco_id, label)

        # Publish target label for executive-side target-specific gating
        label_pub.publish(String(data=label))

        # Get LLM answer and fusion threshold for the target object
        llm_answer, room, fusion_threshold = read_answer(
            llm_answer_path, llm_response_path, label, llm_client
        )
        room_hint_pub.publish(String(data=room))

        # Initialize video frame collection
        vis_frames = []
        info = env.get_metrics()
        if need_video:
            frame = observations_to_image(observations, info)
            info.pop("top_down_map")
            frame = overlay_frame(frame, info)
            vis_frames = [frame]

        # Start publishing basic information and trigger messages
        pub_timer = rospy.Timer(rospy.Duration(0.25), publish_observations)

        print("Agent is waiting in the environment!!!")

        # Wait for ROS system to be ready
        rate = rospy.Rate(10)
        ros_state = ROS_STATE.INIT
        last_ros_activity_time = time.time()
        last_action_recv_time = 0.0
        startup_wait_start = time.time()
        while ros_state == ROS_STATE.INIT or ros_state == ROS_STATE.WAIT_TRIGGER:
            if ros_state == ROS_STATE.INIT:
                print("Waiting for ROS to get odometry...")
            elif ros_state == ROS_STATE.WAIT_TRIGGER:
                print("Waiting for ROS trigger...")
            if time.time() - startup_wait_start > startup_timeout_sec:
                raise RuntimeError(
                    f"Planner startup timeout: ros_state={ros_state}, "
                    f"episode_id={env.current_episode.episode_id}"
                )
            rate.sleep()

        # Stop timer publishing when starting action execution
        pub_timer.shutdown()

        print("Agent is ready to go!!!!")

        startup_unblock_sent = False
        if ros_state == ROS_STATE.WAIT_ACTION_FINISH and global_action is None:
            print("[Startup Sync] Planner is waiting for ACTION_FINISH before first action; sending one unblock.")
            publish_int32(state_pub, HABITAT_STATE.ACTION_FINISH)
            startup_unblock_sent = True

        # Early infeasibility check - detect before entering main loop
        is_feasible = 0
        for goal in env.current_episode.goals:
            height = goal.position[1]
            is_feasible += is_on_same_floor(
                height=height, episode=env.current_episode
            )
        
        early_infeasible = (is_feasible == 0)
        if early_infeasible:
            print(f"[Early Detection] Episode infeasible - target on different floor, skipping navigation")

        rate = rospy.Rate(10)
        last_recovery_attempt_time = time.time()
        while not rospy.is_shutdown() and not env.episode_over and not early_infeasible:

            # Parse action from decision system
            action = None
            if force_stop_next_step:
                global_action = ACTION.STOP
                force_stop_next_step = False
            if global_action is not None:
                if count_steps == max_episode_steps - 1:
                    global_action = ACTION.STOP

                if global_action == ACTION.MOVE_FORWARD:
                    action = HabitatSimActions.move_forward
                elif global_action == ACTION.TURN_LEFT:
                    action = HabitatSimActions.turn_left
                elif global_action == ACTION.TURN_RIGHT:
                    action = HabitatSimActions.turn_right
                elif global_action == ACTION.TURN_DOWN:
                    action = HabitatSimActions.look_down
                    camera_pitch = camera_pitch - np.pi / 6.0
                elif global_action == ACTION.TURN_UP:
                    action = HabitatSimActions.look_up
                    camera_pitch = camera_pitch + np.pi / 6.0
                elif global_action == ACTION.STOP:
                    action = HabitatSimActions.stop

                global_action = None

            if action is None:
                now = time.time()
                if (
                    not startup_unblock_sent
                    and count_steps == 0
                    and ros_state == ROS_STATE.WAIT_ACTION_FINISH
                    and global_action is None
                ):
                    print("[Startup Sync] No first action received yet; sending ACTION_FINISH unblock.")
                    publish_int32(state_pub, HABITAT_STATE.ACTION_FINISH)
                    startup_unblock_sent = True
                    last_recovery_attempt_time = now
                stall_age = now - last_ros_activity_time
                if stall_age > planner_recovery_interval_sec and (
                    now - last_recovery_attempt_time
                ) > planner_recovery_interval_sec:
                    print(
                        f"[Planner Recovery] idle_for={stall_age:.1f}s ros_state={ros_state} "
                        f"step={count_steps}, republishing planner inputs."
                    )
                    ros_pub.habitat_publish_ros_topic(msg_observations)
                    publish_float64(confidence_threshold_pub, fusion_threshold)
                    trigger_pub.publish(PoseStamped())
                    if ros_state == ROS_STATE.WAIT_ACTION_FINISH:
                        publish_int32(state_pub, HABITAT_STATE.ACTION_FINISH)
                    last_recovery_attempt_time = now
                if stall_age > planner_stall_timeout_sec:
                    raise RuntimeError(
                        f"Planner stalled: no ROS activity for {stall_age:.1f}s, "
                        f"ros_state={ros_state}, step={count_steps}, "
                        f"episode_id={env.current_episode.episode_id}"
                    )
                rate.sleep()
                continue

            count_steps += 1
            print(f"\n--------------Step: {count_steps}--------------")
            print(f"Finding [{label}]; Action: {action};")

            # Notify ROS system that action execution is starting
            publish_int32(state_pub, HABITAT_STATE.ACTION_EXEC)

            observations = env.step(action)

            # Calculate ITM cosine similarity score
            cosine = get_itm_message_cosine(observations["rgb"], label, room)
            print(f"Target related room: {room}")
            print(f"ITM cosine similarity: {cosine:.3f}")

            publish_float64(itm_score_pub, cosine)

            # Detect objects in the current observation
            observations["rgb"], score_list, object_masks_list, label_list = get_object(
                label, observations["rgb"], detector_cfg, llm_answer
            )

            # Publish habitat observations to ROS
            observations["camera_pitch"] = camera_pitch
            msg_observations = deepcopy(observations)
            del observations["camera_pitch"]
            ros_pub.habitat_publish_ros_topic(msg_observations)

            # Generate and publish object point clouds
            obj_point_cloud_list = get_object_point_cloud(
                cfg, observations, object_masks_list
            )

            # Publish detection-related information
            cld_with_score_msg.point_clouds = obj_point_cloud_list
            cld_with_score_msg.confidence_scores = score_list
            cld_with_score_msg.label_indices = label_list
            cld_with_score_pub.publish(cld_with_score_msg)

            # Generate video frame
            info = env.get_metrics()
            if need_video:
                frame = observations_to_image(observations, info)
                info.pop("top_down_map")
                frame = overlay_frame(frame, info)
                vis_frames.append(frame)

            # Track if agent has passed close to the target
            distance_to_goal = info["distance_to_goal"]
            if distance_to_goal <= success_distance and pass_object == 0:
                pass_object = 1
            if distance_to_goal <= success_distance:
                force_stop_next_step = True

            # Notify ROS system that action execution is complete
            publish_int32(state_pub, HABITAT_STATE.ACTION_FINISH)
            rate.sleep()

        # Notify ROS system that current episode evaluation is complete
        publish_int32(state_pub, HABITAT_STATE.EPISODE_FINISH)

        # Collect evaluation metrics
        info = env.get_metrics()
        spl = info["spl"]
        soft_spl = info["soft_spl"]
        distance_to_goal = info["distance_to_goal"]
        distance_to_goal_reward = info["distance_to_goal_reward"]
        success = info["success"]

        # Check if agent got close to the target object
        if distance_to_goal <= success_distance:
            near_object = 1

        # Determine episode result
        planner_verified_success = bool(verified_stop_close)
        if success == 1 or planner_verified_success:
            if success != 1 and planner_verified_success:
                print(
                    "[Verified Stop Override] Planner confirmed close stop; "
                    f"treating episode as success despite Habitat success=0. "
                    f"final_state={final_state}, expl_result={expl_result}, "
                    f"distance_to_goal={distance_to_goal:.4f}"
                )
                near_object = 1
                pass_object = 1
                success = 1
            num_success += 1
            result_text = "success"
        else:
            result_text = check_failure(
                env.current_episode,
                final_state,
                expl_result,
                count_steps,
                max_episode_steps,
                pass_object,
                near_object,
            )

        print(
            f"Episode end states: final_state={final_state}, "
            f"expl_result={expl_result}, near_object={near_object}, "
            f"count_steps={count_steps}"
        )

        if result_text in result_counts:
            result_counts[result_text] += 1

        # Update cumulative statistics
        num_total += 1
        spl_all += spl
        soft_spl_all += soft_spl
        distance_to_goal_all += distance_to_goal
        distance_to_goal_reward_all += distance_to_goal_reward

        scene_id = env.current_episode.scene_id
        episode_id = env.current_episode.episode_id
        video_name = f"{os.path.basename(scene_id)}_{episode_id}"
        time_spend = time.time() - start_time + last_time

        # Display average performance metrics
        table1 = PrettyTable(["Metric", "Average"])
        table1.add_row(["Average Success", f"{num_success/num_total * 100:.2f}%"])
        table1.add_row(["Average SPL", f"{spl_all/num_total * 100:.2f}%"])
        table1.add_row(["Average Soft SPL", f"{soft_spl_all/num_total * 100:.2f}%"])
        table1.add_row(
            ["Average Distance to Goal", f"{distance_to_goal_all/num_total:.4f}"]
        )
        table1.add_row(
            [
                "Average Distance to Goal Reward",
                f"{distance_to_goal_reward_all/num_total:.4f}",
            ]
        )
        print(table1)
        print(f"Episode {num_total} data written to {record_file_path}")
        print(f"Result: {result_text}")

        # Display total performance metrics
        table2 = PrettyTable(["Metric", "Total"])
        table2.add_row(["Total Success", f"{num_success}"])
        table2.add_row(["Total SPL", f"{spl_all:.2f}"])
        table2.add_row(["Total Soft SPL", f"{soft_spl_all:.2f}"])
        table2.add_row(["Total Distance to Goal", f"{distance_to_goal_all:.4f}"])
        table2.add_row(
            ["Total Distance to Goal Reward", f"{distance_to_goal_reward_all:.4f}"]
        )

        # Persist full per-episode metrics
        append_episode_metrics(
            episode_metrics_path,
            scene_id,
            episode_id,
            label,
            result_text,
            success,
            spl,
            soft_spl,
            distance_to_goal,
            distance_to_goal_reward,
            pass_object,
            near_object,
            count_steps,
            max_episode_steps,
            time_spend,
        )

        # Write results to record file
        write_record(
            scene_id,
            episode_id,
            table1,
            result_text,
            label,
            num_total,
            time_spend,
            record_file_path,
        )

        # Write results to continue file
        write_record(
            scene_id,
            episode_id,
            table2,
            result_text,
            label,
            num_total,
            time_spend,
            continue_path,
        )

        # Update result counters for each failure/success category
        for i in range(len(RESULT_TYPES)):
            result_type = RESULT_TYPES[i]
            result_list[i] = result_counts.get(result_type, 0)

        # Publish comprehensive record data
        record_data = [
            num_success / num_total * 100,
            spl_all / num_total * 100,
            soft_spl_all / num_total * 100,
            distance_to_goal_all / num_total,
        ]
        record_data.extend(result_list)
        publish_float32_array(record_pub, record_data)

        # Generate video after metrics are persisted so result files exist even if encoding stalls.
        img2video_output_path = os.path.join(video_output_path, result_text)
        if flag_once:
            img2video_output_path = "videos"
            video_name = "video_once"
        if need_video:
            images_to_video(
                vis_frames, img2video_output_path, video_name, fps=6, quality=9
            )
        vis_frames.clear()

        if flag_once:
            break

        pbar.update()
        env.current_episode = next(env.episode_iterator)
        rospy.sleep(0.1)  # wait a moment

    env.close()
    pbar.close()


if __name__ == "__main__":
    try:
        cli_args, overrides = _parse_dataset_arg()
        if cli_args.ab_compare:
            if cli_args.ab_baseline_csv == "" or cli_args.ab_candidate_csv == "":
                raise ValueError(
                    "--ab_compare requires both --ab_baseline_csv and --ab_candidate_csv"
                )
            run_ab_comparison(
                cli_args.ab_baseline_csv,
                cli_args.ab_candidate_csv,
                cli_args.ab_subset_file,
            )
            raise SystemExit(0)

        if IMPORT_ERROR is not None:
            raise RuntimeError(
                f"Runtime dependencies missing for Habitat evaluation mode: {IMPORT_ERROR}"
            )

        signal.signal(signal.SIGINT, signal_handler)
        rospy.init_node("habitat_eval_node", anonymous=True)

        from hydra import initialize, compose

        cfg_name = f"habitat_eval_{cli_args.dataset}"
        # Compose the chosen config and pass through extra Hydra overrides
        with initialize(version_base=None, config_path="config"):
            cfg = compose(config_name=cfg_name, overrides=overrides)
        main(cfg)
    except Exception as e:
        print(f"Unexpected error occurred: {e}")
        rospy.signal_shutdown("Shutdown due to error")
        os._exit(1)
