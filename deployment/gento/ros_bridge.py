"""Small ROS2 bridge for running Gento directly from a StarVLA checkout.

ROS imports are intentionally delayed until :meth:`GentoROSBridge.connect` so
the pure deployment adapters and their tests do not require a ROS installation.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Mapping
from typing import Any

import numpy as np

from deployment.gento.config import GentoConfig
from deployment.gento.policy_client import RIGHT_ACTION_ORDER

logger = logging.getLogger(__name__)

LEFT_JOINTS = tuple(f"Joint{index}_L" for index in range(1, 8))
RIGHT_JOINTS = tuple(f"Joint{index}_R" for index in range(1, 8))
BODY_JOINTS = ("waist_joint_1", "waist_joint_2", "waist_joint_3")
HEAD_JOINTS = ("Head_J1_Joint", "Head_J2_Joint")
GRIPPERS = ("gripper_L", "gripper_R")
COMMAND_JOINTS = (*LEFT_JOINTS, *RIGHT_JOINTS, *BODY_JOINTS, *HEAD_JOINTS)


def decode_crop_rgb(
    payload: bytes,
    crop_tlhw: tuple[int, int, int, int],
    source_hw: tuple[int, int] | None = None,
) -> np.ndarray:
    """Decode one compressed ROS image and apply the training ROI."""
    import cv2

    encoded = np.frombuffer(payload, dtype=np.uint8)
    bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("OpenCV failed to decode a compressed camera frame")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if source_hw is not None and rgb.shape[:2] != source_hw:
        raise ValueError(
            f"decoded image shape {rgb.shape[:2]} does not match expected source_hw {source_hw}"
        )
    top, left, height, width = crop_tlhw
    if top + height > rgb.shape[0] or left + width > rgb.shape[1]:
        raise ValueError(
            f"crop {crop_tlhw} exceeds decoded image shape {rgb.shape}"
        )
    return np.ascontiguousarray(rgb[top : top + height, left : left + width])


class GentoROSBridge:
    """Subscribe to Gento feedback/cameras and optionally publish commands."""

    def __init__(self, config: GentoConfig, *, commanding: bool = False) -> None:
        self.config = config
        self.commanding = commanding
        self._lock = threading.RLock()
        self._arm_positions = np.zeros(14, dtype=np.float64)
        self._arm_efforts = np.zeros(14, dtype=np.float64)
        self._body_positions = np.zeros(3, dtype=np.float64)
        self._head_positions = np.zeros(2, dtype=np.float64)
        self._feedback_received_at: float | None = None
        self._camera_payloads: dict[str, tuple[bytes, float]] = {}
        self._left_gripper = float(config.initial_left_gripper)
        self._right_gripper = float(config.initial_right_gripper)
        self._last_commands: dict[str, float] = {}
        self._teleop_message = None
        self._teleop_received_at: float | None = None
        self._episode_event: str | None = None
        self._last_episode_event_at = 0.0
        self._last_clock_warning_at = 0.0
        self._node = None
        self._executor = None
        self._spin_thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._owns_rclpy = False
        self._left_publisher = None
        self._right_publisher = None
        self._body_publisher = None
        self._head_publisher = None
        self._left_gripper_publisher = None
        self._right_gripper_publisher = None
        self._JointcmdArm = None
        self._JointcmdBody = None
        self._JointcmdHead = None
        self._Float32 = None

    def _on_feedback(self, message: Any) -> None:
        positions = np.asarray(message.arm_positions, dtype=np.float64)
        efforts = np.asarray(message.arm_efforts, dtype=np.float64)
        body = np.asarray(getattr(message, "body_positions", ()), dtype=np.float64)
        head = np.asarray(getattr(message, "head_positions", ()), dtype=np.float64)
        if positions.size < 14 or efforts.size < 14 or body.size < 3 or head.size < 2:
            logger.error(
                "Ignoring malformed joint feedback: arms=%d efforts=%d body=%d head=%d",
                positions.size,
                efforts.size,
                body.size,
                head.size,
            )
            return
        if not all(
            np.isfinite(values).all()
            for values in (positions[:14], efforts[:14], body[:3], head[:2])
        ):
            logger.error("Ignoring non-finite joint feedback")
            return
        with self._lock:
            self._arm_positions = positions[:14].copy()
            self._arm_efforts = efforts[:14].copy()
            self._body_positions = body[:3].copy()
            self._head_positions = head[:2].copy()
            self._feedback_received_at = time.monotonic()
        self._check_clock_drift(message)

    def _check_clock_drift(self, message: Any) -> None:
        stamp = getattr(getattr(message, "header", None), "stamp", None)
        if stamp is None:
            return
        seconds = float(getattr(stamp, "sec", 0)) + float(getattr(stamp, "nanosec", 0)) * 1e-9
        if seconds <= 1e6:
            return
        drift = abs(time.time() - seconds)
        now = time.monotonic()
        if drift > self.config.clock_drift_threshold_s and now - self._last_clock_warning_at > 5.0:
            self._last_clock_warning_at = now
            logger.warning(
                "joint_feedback clock drift is %.3fs (threshold %.3fs); synchronize robot/workstation clocks",
                drift,
                self.config.clock_drift_threshold_s,
            )

    def _on_camera(self, name: str, message: Any) -> None:
        payload = bytes(message.data)
        if not payload:
            return
        with self._lock:
            self._camera_payloads[name] = (payload, time.monotonic())

    def _on_teleop(self, message: Any) -> None:
        with self._lock:
            self._teleop_message = message
            self._teleop_received_at = time.monotonic()

    def _on_episode_event(self, message: Any) -> None:
        now = time.monotonic()
        event = str(message.data).strip().lower()
        if event not in {"save", "discard"}:
            return
        with self._lock:
            if now - self._last_episode_event_at < self.config.teleop.episode_event_cooldown_s:
                return
            self._last_episode_event_at = now
            self._episode_event = event

    def connect(self) -> None:
        """Create ROS subscriptions and wait for one valid sample from every input."""
        import rclpy
        from marvin_msgs.msg import JointcmdArm, JointcmdBody, JointcmdHead, Jointfeedback
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.node import Node
        from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import CompressedImage
        from std_msgs.msg import Float32, String

        if not rclpy.ok():
            rclpy.init()
            self._owns_rclpy = True
        self._JointcmdArm = JointcmdArm
        self._JointcmdBody = JointcmdBody
        self._JointcmdHead = JointcmdHead
        self._Float32 = Float32
        self._node = Node("starvla_gento_workstation")
        subscription_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
        )
        camera_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        publisher_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
        )
        self._node.create_subscription(
            Jointfeedback,
            self.config.feedback_topic,
            self._on_feedback,
            subscription_qos,
        )
        for camera in self.config.cameras:
            self._node.create_subscription(
                CompressedImage,
                camera.topic,
                lambda message, name=camera.name: self._on_camera(name, message),
                camera_qos,
            )

        if self.config.teleop is not None and self.config.teleop.enabled:
            from marvin_msgs.msg import TeleopCmd

            self._node.create_subscription(
                TeleopCmd,
                self.config.teleop.unified_cmd_topic,
                self._on_teleop,
                subscription_qos,
            )
            event_qos = QoSProfile(
                reliability=ReliabilityPolicy.RELIABLE,
                history=HistoryPolicy.KEEP_LAST,
                depth=1,
            )
            self._node.create_subscription(
                String,
                self.config.teleop.episode_event_topic,
                self._on_episode_event,
                event_qos,
            )

        if self.commanding:
            self._left_publisher = self._node.create_publisher(
                JointcmdArm, self.config.left_arm_command_topic, publisher_qos
            )
            self._right_publisher = self._node.create_publisher(
                JointcmdArm, self.config.right_arm_command_topic, publisher_qos
            )
            self._body_publisher = self._node.create_publisher(
                JointcmdBody, self.config.body_command_topic, publisher_qos
            )
            self._head_publisher = self._node.create_publisher(
                JointcmdHead, self.config.head_command_topic, publisher_qos
            )
            self._left_gripper_publisher = self._node.create_publisher(
                Float32, self.config.left_gripper_command_topic, publisher_qos
            )
            self._right_gripper_publisher = self._node.create_publisher(
                Float32, self.config.right_gripper_command_topic, publisher_qos
            )

        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self._node)
        self._stop.clear()
        self._spin_thread = threading.Thread(
            target=self._spin,
            daemon=True,
            name="starvla-gento-ros2",
        )
        self._spin_thread.start()
        if self.config.auto_enable:
            if self.commanding:
                self._auto_enable()
            else:
                logger.warning("Ignoring auto_enable in shadow mode")
        self._wait_until_ready()
        logger.info(
            "Gento ROS bridge ready (commanding=%s, cameras=%s)",
            self.commanding,
            [camera.name for camera in self.config.cameras],
        )
        logger.warning(
            "No gripper feedback is available in the validated Gento interface; "
            "state gripper_R starts at %.1f and then tracks this process's last command.",
            self.config.initial_right_gripper,
        )

    def _auto_enable(self) -> None:
        """Match gx-vla's optional set_ready and set_mode(1) service calls."""
        from marvin_msgs.srv import Int as IntService
        from std_srvs.srv import Trigger

        calls = (
            ("control/set_ready", Trigger, Trigger.Request()),
            ("control/set_mode", IntService, IntService.Request()),
        )
        calls[1][2].data = 1
        for name, service_type, request in calls:
            try:
                client = self._node.create_client(service_type, name)
                if not client.wait_for_service(timeout_sec=3.0):
                    logger.warning("auto_enable service %s is unavailable", name)
                    continue
                future = client.call_async(request)
                deadline = time.monotonic() + 2.0
                while not future.done() and time.monotonic() < deadline:
                    time.sleep(0.02)
                logger.info(
                    "auto_enable %s: %s",
                    name,
                    future.result() if future.done() else "pending",
                )
            except Exception:
                logger.exception("auto_enable call failed: %s", name)

    def _spin(self) -> None:
        while not self._stop.is_set():
            try:
                self._executor.spin_once(timeout_sec=0.02)
            except Exception:
                if not self._stop.is_set():
                    logger.exception("ROS2 executor error")
                    time.sleep(0.05)

    def _wait_until_ready(self) -> None:
        deadline = time.monotonic() + self.config.startup_timeout_s
        camera_names = {camera.name for camera in self.config.cameras}
        while time.monotonic() < deadline:
            with self._lock:
                ready = (
                    self._feedback_received_at is not None
                    and camera_names.issubset(self._camera_payloads)
                )
            if ready:
                return
            time.sleep(0.05)
        with self._lock:
            missing_cameras = sorted(camera_names - self._camera_payloads.keys())
            feedback_missing = self._feedback_received_at is None
        raise TimeoutError(
            "Gento inputs were not ready before timeout: "
            f"feedback_missing={feedback_missing}, missing_cameras={missing_cameras}"
        )

    def get_observation(self) -> dict[str, Any]:
        """Return one coherent inference snapshot and reject stale inputs."""
        now = time.monotonic()
        with self._lock:
            positions = self._arm_positions.copy()
            efforts = self._arm_efforts.copy()
            feedback_at = self._feedback_received_at
            payloads = dict(self._camera_payloads)
            gripper = self._right_gripper
        if feedback_at is None or now - feedback_at > self.config.max_feedback_age_s:
            age = math.inf if feedback_at is None else now - feedback_at
            raise RuntimeError(f"joint feedback is stale ({age:.3f}s)")

        observation: dict[str, Any] = {}
        for index, name in enumerate(RIGHT_JOINTS):
            observation[name] = float(positions[7 + index])
            observation[f"{name}_effort"] = float(efforts[7 + index])
        observation["gripper_R"] = float(gripper)

        for camera in self.config.cameras:
            if camera.name not in payloads:
                raise RuntimeError(f"camera {camera.name!r} has no frame")
            payload, received_at = payloads[camera.name]
            age = now - received_at
            if age > self.config.max_camera_age_s:
                raise RuntimeError(f"camera {camera.name!r} is stale ({age:.3f}s)")
            observation[camera.name] = decode_crop_rgb(
                payload,
                camera.crop_tlhw,
                camera.source_hw,
            )
        return observation

    def _require_fresh_feedback(self) -> None:
        with self._lock:
            received_at = self._feedback_received_at
        age = math.inf if received_at is None else time.monotonic() - received_at
        if age > self.config.max_feedback_age_s:
            raise RuntimeError(f"refusing to command with stale joint feedback ({age:.3f}s)")

    def get_robot_state(self) -> dict[str, float]:
        """Return all position feedback used by hold, reset, and intervention."""
        self._require_fresh_feedback()
        with self._lock:
            arms = self._arm_positions.copy()
            body = self._body_positions.copy()
            head = self._head_positions.copy()
            left_gripper = self._left_gripper
            right_gripper = self._right_gripper
        return {
            **{
                name: float(value)
                for name, value in zip((*LEFT_JOINTS, *RIGHT_JOINTS), arms, strict=True)
            },
            **{name: float(value) for name, value in zip(BODY_JOINTS, body, strict=True)},
            **{name: float(value) for name, value in zip(HEAD_JOINTS, head, strict=True)},
            "gripper_L": float(left_gripper),
            "gripper_R": float(right_gripper),
        }

    def consume_episode_event(self) -> str | None:
        with self._lock:
            event = self._episode_event
            self._episode_event = None
        return event

    def get_teleop_overlay(self) -> dict[str, float]:
        """Return active VR arm/body/head groups; grippers intentionally excluded."""
        if self.config.teleop is None or not self.config.teleop.enabled:
            return {}
        with self._lock:
            message = self._teleop_message
            received_at = self._teleop_received_at
        if message is None or received_at is None:
            return {}
        if time.monotonic() - received_at > self.config.teleop.max_command_age_s:
            return {}

        groups = (
            ("arm_left_active", LEFT_JOINTS, getattr(message, "arm_left", None)),
            ("arm_right_active", RIGHT_JOINTS, getattr(message, "arm_right", None)),
            ("body_active", BODY_JOINTS, getattr(message, "body", None)),
            ("head_active", HEAD_JOINTS, getattr(message, "head", None)),
        )
        overlay: dict[str, float] = {}
        for flag_name, names, group in groups:
            if not bool(getattr(message, flag_name, False)) or group is None:
                continue
            values = np.asarray(getattr(group, "positions", ()), dtype=np.float64)
            if values.size < len(names) or not np.isfinite(values[: len(names)]).all():
                logger.error("Ignoring malformed active teleop group %s", flag_name)
                continue
            overlay.update(
                {name: float(value) for name, value in zip(names, values, strict=False)}
            )
        return overlay

    def reset_command_history(self) -> None:
        self._last_commands.clear()

    def _publish_named(
        self,
        action: Mapping[str, float],
        feedback: Mapping[str, float],
    ) -> None:
        if not self.commanding:
            return
        if self._node is None:
            raise RuntimeError("ROS bridge is not connected")
        stamp = self._node.get_clock().now().to_msg()
        if any(name in action for name in LEFT_JOINTS):
            message = self._JointcmdArm()
            message.header.stamp = stamp
            message.positions = [float(action.get(name, feedback[name])) for name in LEFT_JOINTS]
            self._left_publisher.publish(message)
        if any(name in action for name in RIGHT_JOINTS):
            message = self._JointcmdArm()
            message.header.stamp = stamp
            message.positions = [float(action.get(name, feedback[name])) for name in RIGHT_JOINTS]
            self._right_publisher.publish(message)
        if any(name in action for name in BODY_JOINTS):
            message = self._JointcmdBody()
            message.header.stamp = stamp
            values = [float(action.get(name, feedback[name])) for name in BODY_JOINTS]
            message.positions = values + [0.0] * 3
            self._body_publisher.publish(message)
        if any(name in action for name in HEAD_JOINTS):
            message = self._JointcmdHead()
            message.header.stamp = stamp
            values = [float(action.get(name, feedback[name])) for name in HEAD_JOINTS]
            message.positions = values + [0.0]
            self._head_publisher.publish(message)
        for name, publisher in (
            ("gripper_L", self._left_gripper_publisher),
            ("gripper_R", self._right_gripper_publisher),
        ):
            if name in action:
                message = self._Float32()
                message.data = float(action[name])
                publisher.publish(message)

    def send_named_action(self, action: Mapping[str, float]) -> dict[str, float]:
        """Validate, per-step clamp, and publish any supported named targets."""
        feedback = self.get_robot_state()
        allowed = set(COMMAND_JOINTS) | set(GRIPPERS)
        unknown = set(action) - allowed
        if unknown:
            raise ValueError(f"unsupported Gento action keys: {sorted(unknown)}")

        command: dict[str, float] = {}
        for name, raw_value in action.items():
            value = float(raw_value)
            if not math.isfinite(value):
                raise ValueError(f"action {name!r} must be finite")
            if name in GRIPPERS:
                if not 0.0 <= value <= 1.0:
                    raise ValueError(f"action {name!r} must be in [0, 1]")
            else:
                reference = self._last_commands.get(name, feedback[name])
                value = reference + float(
                    np.clip(
                        value - reference,
                        -self.config.max_joint_delta_per_step,
                        self.config.max_joint_delta_per_step,
                    )
                )
            command[name] = value

        self._publish_named(command, feedback)
        self._last_commands.update(command)
        with self._lock:
            if "gripper_L" in command:
                self._left_gripper = command["gripper_L"]
            if "gripper_R" in command:
                self._right_gripper = command["gripper_R"]
        return command

    def hold(self, overlay: Mapping[str, float] | None = None) -> dict[str, float]:
        """Hold every feedback-backed joint plus the policy-owned right gripper."""
        feedback = self.get_robot_state()
        action = {
            **{
                name: feedback[name]
                for name in (*LEFT_JOINTS, *RIGHT_JOINTS, *BODY_JOINTS, *HEAD_JOINTS)
            },
            "gripper_R": feedback["gripper_R"],
        }
        action.update(overlay or {})
        return self.send_named_action(action)

    def send_policy_action(
        self,
        action: Mapping[str, float],
        overlay: Mapping[str, float] | None = None,
    ) -> dict[str, float]:
        """Clamp and publish one absolute right-arm action row."""
        if tuple(action) != RIGHT_ACTION_ORDER:
            raise ValueError(
                f"action keys must be ordered exactly as {RIGHT_ACTION_ORDER}, got {tuple(action)}"
            )
        values = np.asarray([action[name] for name in RIGHT_ACTION_ORDER], dtype=np.float64)
        if values.shape != (8,) or not np.isfinite(values).all():
            raise ValueError("policy action must contain eight finite values")
        if not 0.0 <= values[7] <= 1.0:
            raise ValueError("right gripper command must be in [0, 1]")

        feedback = self.get_robot_state()
        combined = {
            name: feedback[name]
            for name in (*LEFT_JOINTS, *BODY_JOINTS, *HEAD_JOINTS)
        }
        combined.update({name: float(value) for name, value in zip(RIGHT_ACTION_ORDER, values, strict=True)})
        combined.update(overlay or {})
        sent = self.send_named_action(combined)
        return {name: sent[name] for name in RIGHT_ACTION_ORDER if name in sent}

    def disconnect(self) -> None:
        self._stop.set()
        if self._spin_thread is not None:
            self._spin_thread.join(timeout=1.0)
        if self._executor is not None:
            try:
                self._executor.remove_node(self._node)
                self._executor.shutdown()
            except Exception:
                logger.exception("Failed to stop ROS2 executor cleanly")
        if self._node is not None:
            self._node.destroy_node()
        if self._owns_rclpy:
            import rclpy

            rclpy.try_shutdown()
        self._node = None
        logger.info("Gento ROS bridge disconnected")
