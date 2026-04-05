#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import sys
import queue
import threading
from copy import deepcopy

import cv2
import hydra
import message_filters
import numpy as np
import rospy
import tf.transformations as tft
from cv_bridge import CvBridge
from geometry_msgs.msg import Point, Pose, PoseStamped, Quaternion, Twist
from nav_msgs.msg import Odometry
from omegaconf import DictConfig
from plan_env.msg import MultipleMasksWithConfidence
from sensor_msgs.msg import CompressedImage, Image
from std_msgs.msg import Float64, Int32, String

current_dir = os.path.dirname(os.path.realpath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from basic_utils.object_point_cloud_utils.object_point_cloud import (
    get_object_point_cloud,
)
from llm.answer_reader.answer_reader import read_answer
from vlm.utils.get_itm_message import get_itm_message_cosine
from vlm.utils.get_object_utils import get_object


CLI_AUTO_LABEL_ENV = "APEXNAV_AUTO_LABEL"
CLI_TARGET_ALIASES = {
    "plant": "potted plant",
    "sofa": "couch",
}


ACTION_STOP = 0
ACTION_MOVE_FORWARD = 1
ACTION_TURN_LEFT = 2
ACTION_TURN_RIGHT = 3
ACTION_TURN_DOWN = 4
ACTION_TURN_UP = 5

HABITAT_STATE_READY = 0
HABITAT_STATE_ACTION_EXEC = 1
HABITAT_STATE_ACTION_FINISH = 2
HABITAT_STATE_EPISODE_FINISH = 3


def consume_cli_target_label(argv):
    """Extract a plain positional target label before Hydra parses argv."""
    kept_args = [argv[0]]
    cli_target = None

    for arg in argv[1:]:
        if cli_target is None and not arg.startswith("-") and "=" not in arg:
            cli_target = arg
            continue
        kept_args.append(arg)

    if cli_target is not None:
        cli_target = CLI_TARGET_ALIASES.get(cli_target.strip().lower(), cli_target)

    return cli_target, kept_args


def extract_pose_from_odom(odom_msg):
    """
    Extract GPS (position) and compass (yaw) from standard ROS Odometry for Habitat compatibility.
    """
    pos = odom_msg.pose.pose.position
    orn = odom_msg.pose.pose.orientation

    gps = np.array([pos.x, pos.y, pos.z], dtype=np.float32)

    euler = tft.euler_from_quaternion([orn.x, orn.y, orn.z, orn.w])
    compass_scalar = euler[2]
    compass = np.array([compass_scalar], dtype=np.float32)

    return gps, compass


def ros_pose_to_habitat_gps(ros_gps):
    """Map ROS world position [x, y, z] to Habitat gps convention."""
    return np.array([-ros_gps[1], ros_gps[2], -ros_gps[0]], dtype=np.float32)


class RealWorldNodeLimo:
    def __init__(self, cfg):
        self.config = cfg

        rospy.init_node("real_world_node_limo", anonymous=False)

        self.bridge = CvBridge()

        self.use_compressed_rgb = rospy.get_param("~use_compressed_rgb", True)
        self.use_compressed_depth = rospy.get_param("~use_compressed_depth", True)

        default_rgb_topic = (
            "/camera/color/image_raw/compressed"
            if self.use_compressed_rgb
            else "/camera/color/image_raw"
        )
        default_depth_topic = (
            "/camera/depth/image_raw/compressedDepth"
            if self.use_compressed_depth
            else "/camera/depth/image_raw"
        )

        self.rgb_topic = rospy.get_param("~rgb_topic", default_rgb_topic)
        self.depth_topic = rospy.get_param("~depth_topic", default_depth_topic)
        self.odom_topic = rospy.get_param("~odom_topic", "/odom")
        self.cmd_vel_topic = rospy.get_param("~cmd_vel_topic", "/cmd_vel")

        rgb_msg_type = CompressedImage if self.use_compressed_rgb else Image
        depth_msg_type = CompressedImage if self.use_compressed_depth else Image

        self.rgb_sub_ = message_filters.Subscriber(self.rgb_topic, rgb_msg_type)
        self.depth_sub_ = message_filters.Subscriber(self.depth_topic, depth_msg_type)
        self.odom_sub_ = message_filters.Subscriber(self.odom_topic, Odometry)

        rospy.loginfo(
            "[topic] rgb=%s (%s), depth=%s (%s), odom=%s",
            self.rgb_topic,
            "compressed" if self.use_compressed_rgb else "raw",
            self.depth_topic,
            "compressedDepth" if self.use_compressed_depth else "raw",
            self.odom_topic,
        )

        self.confidence_threshold_pub_ = rospy.Publisher(
            "/detector/confidence_threshold", Float64, queue_size=10
        )
        self.itm_score_pub_ = rospy.Publisher(
            "/blip2/cosine_score", Float64, queue_size=10
        )
        self.cld_with_score_pub_ = rospy.Publisher(
            "/detector/clouds_with_scores", MultipleMasksWithConfidence, queue_size=10
        )
        self.detect_img_pub_ = rospy.Publisher(
            "/detector/detect_img", Image, queue_size=10
        )
        self.label_pub_ = rospy.Publisher("/detector/label", String, queue_size=1, latch=True)
        self.trigger_pub_ = rospy.Publisher("/move_base_simple/goal", PoseStamped, queue_size=1)

        self.habitat_rgb_pub_ = rospy.Publisher("/habitat/camera_rgb", Image, queue_size=10)
        self.habitat_depth_pub_ = rospy.Publisher("/habitat/camera_depth", Image, queue_size=10)
        self.habitat_odom_pub_ = rospy.Publisher("/habitat/odom", Odometry, queue_size=10)
        self.habitat_pose_pub_ = rospy.Publisher("/habitat/sensor_pose", Odometry, queue_size=10)
        self.habitat_state_pub_ = rospy.Publisher("/habitat/state", Int32, queue_size=10)

        self.sync_all = message_filters.ApproximateTimeSynchronizer(
            [self.rgb_sub_, self.depth_sub_, self.odom_sub_],
            queue_size=10,
            slop=0.3,
        )
        self.sync_all.registerCallback(self.sync_callback)

        self.latest_yaw = None
        self.latest_position = None
        self.latest_orientation = None
        rospy.Subscriber(self.odom_topic, Odometry, self.odom_callback, queue_size=10)

        # 异步处理队列和线程
        self.processing_queue = queue.Queue(maxsize=5)
        self.processing_thread = threading.Thread(target=self._processing_worker)
        self.processing_thread.daemon = True
        self.processing_thread.start()
        self.processing_sync = False  # 保留用于兼容性

        llm_cfg = self.config.llm
        self.llm_answer_path = llm_cfg.llm_answer_path
        self.llm_response_path = llm_cfg.llm_response_path
        self.llm_client = llm_cfg.llm_client

        self.label = None
        self.llm_answer = []
        self.room = None
        self.fusion_score = 0.0

        self.camera_height = float(self.config.habitat_sensor.camera_height)
        self.depth_min = float(self.config.habitat_sensor.camera_min_depth)
        self.depth_max = float(self.config.habitat_sensor.camera_max_depth)
        self.depth_range = self.depth_max - self.depth_min
        self._warned_resolution_mismatch = False
        self.initial_spin_enabled = rospy.get_param("~initial_spin_enabled", True)
        self.initial_spin_wait = rospy.get_param("~initial_spin_wait", 2.0)
        self.initial_spin_omega = rospy.get_param("~initial_spin_omega", 1.0)
        self.initial_spin_angle = rospy.get_param("~initial_spin_angle", float(2.0 * np.pi))
        self.initial_spin_rate = float(rospy.get_param("~initial_spin_rate", 20.0))
        self.initial_spin_pub_wait = float(rospy.get_param("~initial_spin_pub_wait", 2.0))
        self.auto_start_enabled = rospy.get_param("~auto_start_enabled", True)
        cli_auto_label = os.environ.get(CLI_AUTO_LABEL_ENV)
        default_auto_label = cli_auto_label if cli_auto_label else "chair"
        self.auto_label = rospy.get_param("~auto_label", default_auto_label)
        self.auto_trigger_timeout = float(rospy.get_param("~auto_trigger_timeout", 10.0))
        self.auto_trigger_retry_sec = float(rospy.get_param("~auto_trigger_retry_sec", 0.5))

        self.fse_action_rate = float(rospy.get_param("~fse_action_rate", 20.0))
        self.fse_forward_speed = float(rospy.get_param("~fse_forward_speed", 0.12))
        self.fse_turn_speed = float(rospy.get_param("~fse_turn_speed", float(np.pi / 3.0)))
        self.fse_forward_distance = float(rospy.get_param("~fse_forward_distance", 0.15))
        self.fse_turn_angle = float(rospy.get_param("~fse_turn_angle", float(np.pi / 6.0)))
        self.fse_action_settle = float(rospy.get_param("~fse_action_settle", 0.08))
        self.fse_collision_stop_distance = float(
            rospy.get_param("~fse_collision_stop_distance", 0.45)
        )
        self.fse_collision_depth_timeout = float(
            rospy.get_param("~fse_collision_depth_timeout", 0.6)
        )
        self.fse_collision_roi_left = float(rospy.get_param("~fse_collision_roi_left", 0.28))
        self.fse_collision_roi_right = float(rospy.get_param("~fse_collision_roi_right", 0.72))
        self.fse_collision_roi_top = float(rospy.get_param("~fse_collision_roi_top", 0.18))
        self.fse_collision_roi_bottom = float(rospy.get_param("~fse_collision_roi_bottom", 0.72))
        self.fse_collision_percentile = float(
            rospy.get_param("~fse_collision_percentile", 12.0)
        )

        self._fse_cmd_pub = None
        self._fse_action_queue = queue.Queue(maxsize=32)
        self._fse_worker_thread = None
        self._fse_worker_started = False
        self._fse_worker_lock = threading.Lock()
        self._latest_depth_lock = threading.Lock()
        self._latest_depth_meters = None
        self._latest_depth_stamp = None

        self.plan_action_sub_ = rospy.Subscriber(
            "/habitat/plan_action", Int32, self.plan_action_callback, queue_size=20
        )

        rospy.Subscriber("/detector/label", String, self.label_callback, queue_size=1)

        rospy.Timer(rospy.Duration(1.0), self.publish_confidence_threshold)

    def _decode_rgb(self, rgb_msg):
        if self.use_compressed_rgb:
            img = self.bridge.compressed_imgmsg_to_cv2(rgb_msg, desired_encoding="rgb8")
            if img is None:
                np_arr = np.frombuffer(rgb_msg.data, np.uint8)
                bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
                if bgr is not None:
                    img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            return img
        return self.bridge.imgmsg_to_cv2(rgb_msg, desired_encoding="rgb8")

    def _decode_depth(self, depth_msg):
        if self.use_compressed_depth:
            depth = None
            try:
                depth = self.bridge.compressed_imgmsg_to_cv2(
                    depth_msg, desired_encoding="passthrough"
                )
            except Exception:
                depth = None

            if depth is None:
                data = depth_msg.data
                png_magic = b"\x89PNG\r\n\x1a\n"
                start = data.find(png_magic)
                if start != -1:
                    np_arr = np.frombuffer(data[start:], np.uint8)
                    depth = cv2.imdecode(np_arr, cv2.IMREAD_UNCHANGED)
            return depth
        return self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding="passthrough")

    def sync_callback(self, rgb_msg, depth_msg, odom_msg):
        """接收同步的传感器数据，放入队列异步处理"""
        # 降采样：只处理 1/3 的帧（提升建图密度）
        self.frame_counter = getattr(self, 'frame_counter', 0) + 1
        if self.frame_counter % 3 != 0:
            return

        try:
            # 非阻塞入队
            self.processing_queue.put_nowait((rgb_msg, depth_msg, odom_msg))
        except queue.Full:
            rospy.logwarn_throttle(1.0, "[ASYNC] Processing queue full, dropping frame at yaw=%.1f°",
                                   np.degrees(self.latest_yaw) if self.latest_yaw else 0)

    def _processing_worker(self):
        """独立线程：从队列中取出数据并处理"""
        rospy.loginfo("[ASYNC] Processing worker thread started")
        while not rospy.is_shutdown():
            try:
                # 阻塞等待，超时1秒
                rgb_msg, depth_msg, odom_msg = self.processing_queue.get(timeout=1.0)
                self._process_frame(rgb_msg, depth_msg, odom_msg)
            except queue.Empty:
                continue
            except Exception as e:
                rospy.logerr("[ASYNC] Worker thread error: %s", e)

    def _process_frame(self, rgb_msg, depth_msg, odom_msg):
        """处理单帧数据（原 sync_callback 的处理逻辑）"""
        self.processing_sync = True
        try:
            rgb_cv = self._decode_rgb(rgb_msg)
            if rgb_cv is None:
                rospy.logwarn_throttle(5.0, "[detect] Failed to decode RGB image")
                return

            depth_img = self._decode_depth(depth_msg)
            if depth_img is None:
                rospy.logwarn_throttle(
                    5.0,
                    "[detect] Failed to decode depth image from topic: %s",
                    self.depth_topic,
                )
                return

            if rgb_cv.shape[:2] != depth_img.shape[:2]:
                if not self._warned_resolution_mismatch:
                    rospy.logwarn(
                        "[detect] RGB/Depth resolution mismatch: rgb=%s depth=%s. "
                        "Resizing RGB to depth resolution for aligned projection.",
                        str(rgb_cv.shape[:2]),
                        str(depth_img.shape[:2]),
                    )
                    self._warned_resolution_mismatch = True
                depth_h, depth_w = depth_img.shape[:2]
                rgb_cv = cv2.resize(rgb_cv, (depth_w, depth_h), interpolation=cv2.INTER_LINEAR)

            if depth_img.dtype == np.uint16:
                depth_in_meters = depth_img.astype(np.float32) / 1000.0
            else:
                depth_in_meters = depth_img.astype(np.float32)

            safe_depth = depth_in_meters.copy()
            safe_depth[~np.isfinite(safe_depth)] = np.nan
            safe_depth[safe_depth <= 0.05] = np.nan
            with self._latest_depth_lock:
                self._latest_depth_meters = safe_depth
                self._latest_depth_stamp = rgb_msg.header.stamp

            depth_in_meters = np.clip(depth_in_meters, self.depth_min, self.depth_max)
            depth_range = self.depth_range
            if abs(depth_range) < 1e-6:
                rospy.logwarn_throttle(5.0, "depth range is too small, fallback to 1.0")
                depth_range = 1.0
            normalize_depth_img = (depth_in_meters - self.depth_min) / depth_range

            rgb_stamp = rgb_msg.header.stamp

            depth_cv = np.expand_dims(normalize_depth_img, axis=-1)
            ros_gps, ros_compass = extract_pose_from_odom(odom_msg)
            habitat_gps = ros_pose_to_habitat_gps(ros_gps)
            habitat_compass = np.array([ros_compass[0]], dtype=np.float32)

            scaled_depth_img = (normalize_depth_img * 65535.0).astype(np.uint16)
            mapped_depth_msg = self.bridge.cv2_to_imgmsg(scaled_depth_img, encoding="16UC1")
            mapped_depth_msg.header.frame_id = "base_link"
            mapped_depth_msg.header.stamp = rgb_stamp
            self.habitat_depth_pub_.publish(mapped_depth_msg)

            copy_compass = deepcopy(habitat_compass[0])
            sensor_pose = Odometry()
            sensor_pose.header.stamp = rgb_stamp
            sensor_pose.header.frame_id = "world"
            sensor_pose.child_frame_id = "base_link"
            sensor_pose.pose.pose = Pose(
                position=Point(-habitat_gps[2], -habitat_gps[0], habitat_gps[1] + self.camera_height),
                orientation=Quaternion(
                    *tft.quaternion_from_euler(np.pi / 2.0, np.pi, copy_compass + np.pi / 2.0)
                ),
            )
            self.habitat_pose_pub_.publish(sensor_pose)

            mapped_rgb_msg = self.bridge.cv2_to_imgmsg(rgb_cv, encoding="rgb8")
            mapped_rgb_msg.header.frame_id = "base_link"
            mapped_rgb_msg.header.stamp = rgb_stamp
            self.habitat_rgb_pub_.publish(mapped_rgb_msg)

            habitat_odom = Odometry()
            habitat_odom.header.stamp = rgb_stamp
            habitat_odom.header.frame_id = "world"
            habitat_odom.child_frame_id = "base_link"
            habitat_odom.pose.pose = Pose(
                position=Point(-habitat_gps[2], -habitat_gps[0], habitat_gps[1]),
                orientation=Quaternion(*tft.quaternion_from_euler(0.0, 0.0, copy_compass)),
            )
            self.habitat_odom_pub_.publish(habitat_odom)

            cld_with_score_msg = MultipleMasksWithConfidence()
            cld_with_score_msg.point_clouds = []
            cld_with_score_msg.confidence_scores = []
            cld_with_score_msg.label_indices = []

            if self.label is None:
                rospy.logwarn_throttle(5.0, "[detect] Waiting for target label on /detector/label")
                return

            detect_img, score_list, object_masks_list, label_list = get_object(
                self.label, rgb_cv, self.config.detector, self.llm_answer
            )

            observations = {
                "depth": depth_cv,
                "gps": habitat_gps,
                "compass": habitat_compass,
            }

            obj_point_cloud_list = get_object_point_cloud(
                self.config, observations, object_masks_list
            )
            cld_with_score_msg.point_clouds = obj_point_cloud_list
            cld_with_score_msg.confidence_scores = score_list
            cld_with_score_msg.label_indices = label_list

            self.detect_img_pub_.publish(
                self.bridge.cv2_to_imgmsg(detect_img, encoding="rgb8")
            )

            self.cld_with_score_pub_.publish(cld_with_score_msg)

            cosine = get_itm_message_cosine(rgb_cv, self.label, self.room)
            rospy.loginfo_throttle(2.0, "value: Computed cosine score: %.3f", cosine)

            itm_score_msg = Float64()
            itm_score_msg.data = cosine
            self.itm_score_pub_.publish(itm_score_msg)

        except Exception as e:
            rospy.logerr("detect: Error in synchronized processing: %s", e)
        finally:
            self.processing_sync = False

    def label_callback(self, msg):
        try:
            new_label = str(msg.data)
            if new_label == self.label:
                return
            self.label = new_label
            rospy.loginfo("Received target label: %s", self.label)
            try:
                self.llm_answer, self.room, self.fusion_score = read_answer(
                    self.llm_answer_path, self.llm_response_path, self.label, self.llm_client
                )
            except Exception:
                self.llm_answer = []
                self.room = None
                self.fusion_score = 0.0
        except Exception as e:
            rospy.logerr("label_callback: Error processing label message: %s", e)

    def publish_confidence_threshold(self, event):
        confidence_threshold_msg = Float64()
        threshold = self.fusion_score if self.fusion_score > 0.0 else 0.5
        threshold = float(np.clip(threshold, 0.0, 1.0))
        confidence_threshold_msg.data = threshold
        self.confidence_threshold_pub_.publish(confidence_threshold_msg)

    def odom_callback(self, odom_msg):
        try:
            pos = odom_msg.pose.pose.position
            orn = odom_msg.pose.pose.orientation
            self.latest_position = (float(pos.x), float(pos.y), float(pos.z))
            self.latest_orientation = (
                float(orn.x),
                float(orn.y),
                float(orn.z),
                float(orn.w),
            )
            euler = tft.euler_from_quaternion([orn.x, orn.y, orn.z, orn.w])
            self.latest_yaw = float(euler[2])
        except Exception as e:
            rospy.logwarn_throttle(5.0, "odom_callback parse failed: %s", e)

    @staticmethod
    def _angle_diff(a, b):
        return float(np.arctan2(np.sin(a - b), np.cos(a - b)))

    @staticmethod
    def _publish_stop(cmd_pub, repeat=3, rate_hz=20.0):
        stop_msg = Twist()
        stop_msg.linear.x = 0.0
        stop_msg.angular.z = 0.0
        rate = rospy.Rate(max(rate_hz, 1.0))
        for _ in range(repeat):
            if rospy.is_shutdown():
                break
            cmd_pub.publish(stop_msg)
            rate.sleep()

    def _wait_cmd_vel_subscriber(self, cmd_pub):
        if self.initial_spin_pub_wait <= 1e-3:
            return
        start_t = rospy.Time.now()
        rate = rospy.Rate(10)
        while not rospy.is_shutdown():
            if cmd_pub.get_num_connections() > 0:
                return
            if (rospy.Time.now() - start_t).to_sec() >= self.initial_spin_pub_wait:
                rospy.logwarn(
                    "No subscribers on %s within %.1fs. Still publishing spin command.",
                    self.cmd_vel_topic,
                    self.initial_spin_pub_wait,
                )
                return
            rate.sleep()

    def publish_habitat_state(self, state):
        self.habitat_state_pub_.publish(Int32(data=int(state)))

    def _get_forward_obstacle_distance(self):
        with self._latest_depth_lock:
            depth = None if self._latest_depth_meters is None else self._latest_depth_meters.copy()
            stamp = self._latest_depth_stamp

        if depth is None or stamp is None:
            return None

        if (rospy.Time.now() - stamp).to_sec() > self.fse_collision_depth_timeout:
            return None

        height, width = depth.shape[:2]
        left = int(np.clip(width * self.fse_collision_roi_left, 0, width - 1))
        right = int(np.clip(width * self.fse_collision_roi_right, left + 1, width))
        top = int(np.clip(height * self.fse_collision_roi_top, 0, height - 1))
        bottom = int(np.clip(height * self.fse_collision_roi_bottom, top + 1, height))

        roi = depth[top:bottom, left:right]
        valid = roi[np.isfinite(roi)]
        if valid.size < 20:
            return None

        percentile = float(np.clip(self.fse_collision_percentile, 1.0, 50.0))
        return float(np.percentile(valid, percentile))

    def plan_action_callback(self, msg):
        action = int(msg.data)
        if action not in (
            ACTION_STOP,
            ACTION_MOVE_FORWARD,
            ACTION_TURN_LEFT,
            ACTION_TURN_RIGHT,
            ACTION_TURN_DOWN,
            ACTION_TURN_UP,
        ):
            rospy.logwarn("[fse] Unknown action id: %s. Treat as STOP.", action)
            action = ACTION_STOP

        try:
            self._fse_action_queue.put_nowait(action)
        except queue.Full:
            try:
                _ = self._fse_action_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._fse_action_queue.put_nowait(action)
            except queue.Full:
                rospy.logwarn_throttle(2.0, "[fse] Action queue still full, dropping action=%d", action)

    def _start_fse_action_worker(self, cmd_pub):
        with self._fse_worker_lock:
            self._fse_cmd_pub = cmd_pub
            if self._fse_worker_started:
                return
            self._fse_worker_started = True
            self._fse_worker_thread = threading.Thread(
                target=self._fse_action_worker, name="fse_action_worker", daemon=True
            )
            self._fse_worker_thread.start()
            rospy.loginfo("[fse] Action worker started. Listening on /habitat/plan_action")

    def _fse_action_worker(self):
        while not rospy.is_shutdown():
            try:
                action = self._fse_action_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            if self._fse_cmd_pub is None:
                rospy.logwarn_throttle(2.0, "[fse] cmd_vel publisher not ready, skip action.")
                continue

            try:
                self.publish_habitat_state(HABITAT_STATE_ACTION_EXEC)
                self._execute_discrete_action(action)
            except Exception as exc:
                rospy.logerr("[fse] Action execution failed: %s", exc)
            finally:
                self._publish_stop(self._fse_cmd_pub, repeat=2, rate_hz=self.fse_action_rate)
                if self.fse_action_settle > 1e-3:
                    rospy.sleep(self.fse_action_settle)
                self.publish_habitat_state(HABITAT_STATE_ACTION_FINISH)

    def _execute_discrete_action(self, action):
        if action == ACTION_STOP:
            return

        duration = 0.0
        cmd = Twist()

        if action == ACTION_MOVE_FORWARD:
            speed = max(abs(self.fse_forward_speed), 1e-3)
            cmd.linear.x = speed
            duration = abs(self.fse_forward_distance) / speed
        elif action == ACTION_TURN_LEFT:
            omega = max(abs(self.fse_turn_speed), 1e-3)
            cmd.angular.z = omega
            duration = abs(self.fse_turn_angle) / omega
        elif action == ACTION_TURN_RIGHT:
            omega = max(abs(self.fse_turn_speed), 1e-3)
            cmd.angular.z = -omega
            duration = abs(self.fse_turn_angle) / omega
        elif action in (ACTION_TURN_DOWN, ACTION_TURN_UP):
            rospy.loginfo_throttle(
                5.0,
                "[fse] Received camera pitch action (%d). Limo has fixed camera, using no-op.",
                action,
            )
            return
        else:
            rospy.logwarn("[fse] Unsupported action id=%d, skip.", action)
            return

        duration = max(duration, 0.0)
        if duration <= 1e-3:
            return

        deadline = rospy.Time.now() + rospy.Duration.from_sec(duration)
        rate = rospy.Rate(max(self.fse_action_rate, 1.0))
        while not rospy.is_shutdown() and rospy.Time.now() < deadline:
            if action == ACTION_MOVE_FORWARD:
                obstacle_distance = self._get_forward_obstacle_distance()
                if (
                    obstacle_distance is not None
                    and obstacle_distance <= self.fse_collision_stop_distance
                ):
                    rospy.logwarn(
                        "[fse] Forward action stopped early by depth safety: %.2fm <= %.2fm",
                        obstacle_distance,
                        self.fse_collision_stop_distance,
                    )
                    break
            self._fse_cmd_pub.publish(cmd)
            rate.sleep()

    def auto_start(self):
        if not self.auto_start_enabled:
            rospy.loginfo("Auto start disabled. Waiting for external /move_base_simple/goal trigger.")
            return

        trigger_msg = PoseStamped()
        trigger_msg.header.frame_id = "world"
        if self.latest_position is not None:
            trigger_msg.pose.position = Point(*self.latest_position)
        if self.latest_orientation is not None:
            trigger_msg.pose.orientation = Quaternion(*self.latest_orientation)
        else:
            trigger_msg.pose.orientation.w = 1.0

        start_t = rospy.Time.now()
        while not rospy.is_shutdown():
            elapsed = (rospy.Time.now() - start_t).to_sec()
            if elapsed >= self.auto_trigger_timeout:
                break

            state = None
            try:
                state_msg = rospy.wait_for_message("/ros/state", Int32, timeout=0.2)
                state = state_msg.data
            except Exception:
                pass

            if state == 1:
                trigger_msg.header.stamp = rospy.Time.now()
                self.trigger_pub_.publish(trigger_msg)
                rospy.loginfo("[auto-start] Published trigger to /move_base_simple/goal")
                return

            if self.auto_trigger_retry_sec > 0.0:
                rospy.sleep(self.auto_trigger_retry_sec)

        trigger_msg.header.stamp = rospy.Time.now()
        self.trigger_pub_.publish(trigger_msg)
        rospy.logwarn("[auto-start] /ros/state unavailable or timeout reached; published fallback trigger once")

    def run(self):
        rospy.loginfo("RealWorldNodeLimo running on physical robot...")
        cmd_pub = rospy.Publisher(self.cmd_vel_topic, Twist, queue_size=10)
        self._start_fse_action_worker(cmd_pub)

        if self.initial_spin_enabled and self.initial_spin_omega > 1e-6:
            rospy.loginfo(
                "Waiting %.1f seconds for sensors and mapping to initialize...",
                self.initial_spin_wait,
            )
            rospy.sleep(self.initial_spin_wait)
            self._wait_cmd_vel_subscriber(cmd_pub)
            self._publish_stop(cmd_pub, repeat=3, rate_hz=self.initial_spin_rate)

            rospy.loginfo("Executing initial spin for mapping...")
            twist = Twist()
            twist.linear.x = 0.0
            target_angle = abs(float(self.initial_spin_angle))
            cmd_omega = abs(float(self.initial_spin_omega))
            twist.angular.z = cmd_omega if self.initial_spin_angle >= 0.0 else -cmd_omega

            spin_duration_fallback = target_angle / max(cmd_omega, 1e-3)
            hard_timeout = max(6.0, spin_duration_fallback * 4.0)
            accumulated = 0.0
            last_yaw = self.latest_yaw
            using_odom_feedback = last_yaw is not None

            start_time = rospy.Time.now()
            rate = rospy.Rate(max(self.initial_spin_rate, 1.0))
            while not rospy.is_shutdown():
                cmd_pub.publish(twist)

                elapsed = (rospy.Time.now() - start_time).to_sec()
                if using_odom_feedback:
                    current_yaw = self.latest_yaw
                    if current_yaw is not None:
                        dyaw = self._angle_diff(current_yaw, last_yaw)
                        accumulated += abs(dyaw)
                        last_yaw = current_yaw
                    if accumulated >= target_angle:
                        break
                else:
                    if elapsed >= spin_duration_fallback:
                        break

                if elapsed >= hard_timeout:
                    rospy.logwarn(
                        "Initial spin timeout reached (elapsed=%.2fs, accumulated=%.2f rad, target=%.2f rad)",
                        elapsed,
                        accumulated,
                        target_angle,
                    )
                    break
                rate.sleep()

            self._publish_stop(cmd_pub, repeat=5, rate_hz=self.initial_spin_rate)
            rospy.loginfo("Initial spin complete. Now serving as perception bridge...")
        else:
            rospy.loginfo("Initial spin disabled. Serving as perception bridge directly.")

        if self.auto_label:
            self.label_pub_.publish(String(data=self.auto_label))
            rospy.loginfo("[auto-start] Published label after initialization: %s", self.auto_label)

        self.publish_habitat_state(HABITAT_STATE_READY)
        self.auto_start()
        rospy.spin()


@hydra.main(version_base=None, config_path="config", config_name="real_world_test_limo")
def main(cfg: DictConfig):
    node = RealWorldNodeLimo(cfg)
    node.run()


if __name__ == "__main__":
    cli_target_label, filtered_argv = consume_cli_target_label(sys.argv)
    sys.argv = filtered_argv
    if cli_target_label:
        os.environ[CLI_AUTO_LABEL_ENV] = cli_target_label
    main()
