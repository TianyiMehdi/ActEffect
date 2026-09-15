from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from dataclasses import replace
from concurrent.futures import Future
from threading import Event

import cv2
import numpy as np
import pytest

from deployment.gento.action_smoothing import ActionSmoother, ActionSmoothingConfig
from deployment.gento.config import CameraConfig, GentoConfig, load_config
from deployment.gento.eval import ChunkPlanner, run, save_observation_snapshot
from deployment.gento.policy_client import (
    CAMERA_ORDER,
    RIGHT_ACTION_ORDER,
    STATE_ORDER,
    action_rows,
    build_example,
)
from deployment.gento.reset import ResetConfig, reset_gento_to_pose
from deployment.gento.ros_bridge import (
    BODY_JOINTS,
    HEAD_JOINTS,
    LEFT_JOINTS,
    RIGHT_JOINTS,
    GentoROSBridge,
    decode_crop_rgb,
)
from deployment.gento.shadow_infer import run_once as run_shadow_infer_once
from deployment.gento.teleop import TeleopConfig, TeleopTakeover


def _observation() -> dict:
    observation = {
        name: np.zeros((20, 30, 3), dtype=np.uint8)
        for name in CAMERA_ORDER
    }
    observation.update({name: float(index) for index, name in enumerate(STATE_ORDER)})
    return observation


def test_checked_in_gento_config_matches_training_contract() -> None:
    path = (
        Path(__file__).resolve().parents[2]
        / "deployment/gento/config/gento_insert_usb.yaml"
    )
    config = load_config(path)

    assert config.fps == 50
    assert [camera.name for camera in config.cameras] == list(CAMERA_ORDER)
    assert [camera.crop_tlhw for camera in config.cameras] == [
        (195, 375, 285, 265),
        (60, 580, 560, 580),
        (240, 290, 480, 750),
    ]
    assert config.task == "Pull out the left‑side USB plug, then insert it into the right side."
    assert config.episode_time_s == 12000
    assert config.replan_safety_steps == 5
    assert config.latency_ema_alpha == 0.2
    assert config.action_smoothing.enabled is True
    assert config.action_smoothing.ema_alpha is None
    assert config.action_smoothing.boundary_blend_steps == 8
    assert config.teleop is not None and config.teleop.enabled
    assert config.reset is not None and config.reset.has_targets
    assert config.reset.move_time_s == 5.0
    assert config.reset.fixed_reset_joint_positions["Joint1_R"] == pytest.approx(
        -1.405889630317688
    )


def test_config_rejects_reordered_cameras() -> None:
    cameras = tuple(
        CameraConfig(name=name, topic=f"/{name}", source_hw=(1, 1), crop_tlhw=(0, 0, 1, 1))
        for name in reversed(CAMERA_ORDER)
    )
    with pytest.raises(ValueError, match="ordered exactly"):
        GentoConfig(
            host="127.0.0.1",
            port=10093,
            unnorm_key="new_embodiment",
            task="task",
            fps=50,
            feedback_topic="/feedback",
            right_arm_command_topic="/right",
            left_arm_command_topic="/left",
            right_gripper_command_topic="/gripper",
            cameras=cameras,
        )


def test_config_rejects_server_bind_address_as_client_host() -> None:
    with pytest.raises(ValueError, match="bind address"):
        replace(_runtime_config(), host="0.0.0.0")


def test_build_example_preserves_camera_and_state_order() -> None:
    observation = _observation()
    for index, name in enumerate(CAMERA_ORDER):
        observation[name].fill(index)

    example = build_example(observation, "task")

    assert [int(image[0, 0, 0]) for image in example["image"]] == [0, 1, 2]
    np.testing.assert_array_equal(
        example["state"],
        np.arange(15, dtype=np.float32)[None],
    )


def test_save_observation_snapshot_writes_three_views_and_state(tmp_path) -> None:
    observation = _observation()
    save_observation_snapshot(observation, tmp_path)

    assert {path.name for path in tmp_path.iterdir()} == {
        "overhead.png",
        "waist.png",
        "wrist_right.png",
        "state.json",
    }


def test_action_rows_maps_all_dimensions_in_order() -> None:
    actions = np.tile(np.arange(8, dtype=np.float32), (50, 1))
    rows = action_rows(actions)

    assert tuple(rows[0]) == RIGHT_ACTION_ORDER
    assert list(rows[0].values()) == list(range(8))


def test_decode_crop_rgb_converts_bgr_and_uses_tlhw() -> None:
    bgr = np.zeros((8, 10, 3), dtype=np.uint8)
    bgr[2:6, 3:8] = (10, 20, 30)
    ok, encoded = cv2.imencode(".png", bgr)
    assert ok

    rgb = decode_crop_rgb(encoded.tobytes(), (2, 3, 4, 5), (8, 10))

    assert rgb.shape == (4, 5, 3)
    np.testing.assert_array_equal(rgb[0, 0], [30, 20, 10])
    assert rgb.flags.c_contiguous

    with pytest.raises(ValueError, match="source_hw"):
        decode_crop_rgb(encoded.tobytes(), (2, 3, 4, 5), (9, 10))


def _runtime_config() -> GentoConfig:
    return GentoConfig(
        host="127.0.0.1",
        port=10093,
        unnorm_key="new_embodiment",
        task="task",
        fps=50,
        feedback_topic="/feedback",
        right_arm_command_topic="/right",
        left_arm_command_topic="/left",
        right_gripper_command_topic="/gripper",
        cameras=tuple(
            CameraConfig(name=name, topic=f"/{name}", source_hw=(1, 1), crop_tlhw=(0, 0, 1, 1))
            for name in CAMERA_ORDER
        ),
    )


def test_ros_bridge_clamps_absolute_joint_target_per_control_step() -> None:
    bridge = GentoROSBridge(_runtime_config(), commanding=False)
    bridge._on_feedback(
        SimpleNamespace(
            arm_positions=[0.0] * 14,
            arm_efforts=[0.0] * 14,
            body_positions=[0.0] * 6,
            head_positions=[0.0] * 3,
        )
    )
    command = {
        **{name: 0.25 for name in RIGHT_ACTION_ORDER[:-1]},
        "gripper_R": 1.0,
    }

    first = bridge.send_policy_action(command)
    second = bridge.send_policy_action(command)

    np.testing.assert_allclose(list(first.values())[:7], 0.1)
    np.testing.assert_allclose(list(second.values())[:7], 0.2)
    assert first["gripper_R"] == 1.0
    assert set(bridge._last_commands) == {
        *LEFT_JOINTS,
        *RIGHT_JOINTS,
        *BODY_JOINTS,
        *HEAD_JOINTS,
        "gripper_R",
    }


def test_ros_bridge_rejects_commands_without_fresh_feedback() -> None:
    bridge = GentoROSBridge(_runtime_config(), commanding=False)
    command = {
        **{name: 0.0 for name in RIGHT_ACTION_ORDER[:-1]},
        "gripper_R": 0.0,
    }
    with pytest.raises(RuntimeError, match="stale joint feedback"):
        bridge.send_policy_action(command)


def test_ros_bridge_rejects_feedback_missing_body_or_head() -> None:
    bridge = GentoROSBridge(_runtime_config(), commanding=False)
    bridge._on_feedback(
        SimpleNamespace(
            arm_positions=[0.0] * 14,
            arm_efforts=[0.0] * 14,
            body_positions=[],
            head_positions=[],
        )
    )

    assert bridge._feedback_received_at is None


def test_action_smoother_matches_gx_boundary_and_excludes_gripper() -> None:
    smoother = ActionSmoother(
        ActionSmoothingConfig(
            enabled=True,
            ema_alpha=None,
            boundary_blend_steps=3,
            boundary_blend_curve="linear",
        )
    )
    smoother.update_last_action({"Joint1_R": 0.0, "gripper_R": 0.0})

    outputs = [
        smoother({"Joint1_R": 1.0, "gripper_R": 1.0}, chunk_start=True),
        smoother({"Joint1_R": 1.0, "gripper_R": 1.0}),
        smoother({"Joint1_R": 1.0, "gripper_R": 1.0}),
    ]

    assert [output["Joint1_R"] for output in outputs] == pytest.approx([0.0, 0.5, 1.0])
    assert [output["gripper_R"] for output in outputs] == [1.0, 1.0, 1.0]


def test_teleop_takeover_engages_immediately_and_debounces_release() -> None:
    takeover = TeleopTakeover(release_steps=2)
    assert takeover.update({"Joint1_R": 0.5}) == {"Joint1_R": 0.5}
    assert takeover.update({}) == {"Joint1_R": 0.5}
    assert takeover.update({}) == {}


def test_ros_bridge_teleop_uses_active_groups_and_excludes_grippers() -> None:
    config = replace(_runtime_config(), teleop=TeleopConfig())
    bridge = GentoROSBridge(config, commanding=False)
    bridge._on_teleop(
        SimpleNamespace(
            arm_left_active=False,
            arm_right_active=True,
            body_active=True,
            head_active=False,
            gripper_left_active=True,
            gripper_right_active=True,
            arm_left=SimpleNamespace(positions=[1.0] * 7),
            arm_right=SimpleNamespace(positions=list(range(7))),
            body=SimpleNamespace(positions=[0.1, 0.2, 0.3]),
            head=SimpleNamespace(positions=[0.4, 0.5]),
            gripper_left=1.0,
            gripper_right=1.0,
        )
    )

    overlay = bridge.get_teleop_overlay()

    assert list(overlay) == [*RIGHT_JOINTS, *BODY_JOINTS]
    assert "gripper_L" not in overlay and "gripper_R" not in overlay


def test_ros_bridge_publishes_complete_group_messages() -> None:
    class Message:
        def __init__(self):
            self.header = SimpleNamespace(stamp=None)
            self.positions = []
            self.data = None

    class Publisher:
        def __init__(self):
            self.messages = []

        def publish(self, message):
            self.messages.append(message)

    bridge = GentoROSBridge(_runtime_config(), commanding=True)
    bridge._on_feedback(
        SimpleNamespace(
            arm_positions=list(range(14)),
            arm_efforts=[0.0] * 14,
            body_positions=[0.1, 0.2, 0.3, 9.0, 9.0, 9.0],
            head_positions=[0.4, 0.5, 9.0],
        )
    )
    bridge._node = SimpleNamespace(
        get_clock=lambda: SimpleNamespace(
            now=lambda: SimpleNamespace(to_msg=lambda: "stamp")
        )
    )
    bridge._JointcmdArm = bridge._JointcmdBody = bridge._JointcmdHead = Message
    bridge._Float32 = Message
    bridge._left_publisher = Publisher()
    bridge._right_publisher = Publisher()
    bridge._body_publisher = Publisher()
    bridge._head_publisher = Publisher()
    bridge._left_gripper_publisher = Publisher()
    bridge._right_gripper_publisher = Publisher()

    bridge.send_named_action(
        {
            "Joint1_R": 7.05,
            "waist_joint_2": 0.25,
            "Head_J1_Joint": 0.45,
            "gripper_L": 0.25,
            "gripper_R": 0.75,
        }
    )

    assert bridge._right_publisher.messages[0].positions == pytest.approx(
        [7.05, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0]
    )
    assert bridge._body_publisher.messages[0].positions == pytest.approx(
        [0.1, 0.25, 0.3, 0.0, 0.0, 0.0]
    )
    assert bridge._head_publisher.messages[0].positions == pytest.approx(
        [0.45, 0.5, 0.0]
    )
    assert bridge._left_gripper_publisher.messages[0].data == pytest.approx(0.25)
    assert bridge._right_gripper_publisher.messages[0].data == pytest.approx(0.75)


def test_reset_interpolates_complete_configured_home(monkeypatch) -> None:
    class FakeBridge:
        commanding = True
        config = SimpleNamespace(max_joint_delta_per_step=0.1)

        def __init__(self):
            self.state = {
                **{name: 0.0 for name in (*LEFT_JOINTS, *RIGHT_JOINTS)},
                **{name: 0.0 for name in BODY_JOINTS},
                **{name: 0.0 for name in HEAD_JOINTS},
                "gripper_L": 1.0,
                "gripper_R": 1.0,
            }
            self.commands = []
            self.history_reset = False

        def send_named_action(self, action):
            self.commands.append(dict(action))
            self.state.update(action)
            return dict(action)

        def get_robot_state(self):
            return dict(self.state)

        def reset_command_history(self):
            self.history_reset = True

    bridge = FakeBridge()
    config = ResetConfig(
        reset_time_s=0,
        step_dt_s=0.02,
        move_time_s=0.04,
        gripper_reset_positions={"gripper_L": 0.0, "gripper_R": 0.0},
        fixed_reset_joint_positions={"Joint1_R": 0.2, "waist_lift": 0.1},
    )
    monkeypatch.setattr("deployment.gento.reset.time.sleep", lambda _seconds: None)

    reset_gento_to_pose(bridge, config)

    assert bridge.commands[0] == {"gripper_L": 0.0, "gripper_R": 0.0}
    assert bridge.commands[-1]["Joint1_R"] == pytest.approx(0.2)
    assert bridge.commands[-1]["waist_joint_1"] == pytest.approx(0.1)
    assert bridge.history_reset


def test_reset_refuses_to_publish_in_shadow_mode() -> None:
    bridge = SimpleNamespace(commanding=False)
    with pytest.raises(RuntimeError, match="publication is disabled"):
        reset_gento_to_pose(
            bridge,
            ResetConfig(fixed_reset_joint_positions={"Joint1_R": 0.0}),
        )


def test_commanding_mode_requires_exact_checkpoint_handshake() -> None:
    with pytest.raises(ValueError, match="requires --expected-checkpoint"):
        run(_runtime_config(), commanding=True)


def test_shadow_infer_is_one_shot_and_never_enables_commanding(
    monkeypatch, tmp_path
) -> None:
    checkpoint = tmp_path / "pytorch_model.pt"
    checkpoint.touch()
    output_dir = tmp_path / "output"
    events = []

    class FakeClient:
        metadata = {"ckpt_path": str(checkpoint)}

        def __init__(self, *_args, **kwargs):
            assert Path(kwargs["expected_checkpoint"]) == checkpoint
            events.append("client_connected")

        def infer(self, example):
            assert example["state"].shape == (1, 15)
            relative = np.zeros((50, 8), dtype=np.float32)
            rows = action_rows(relative)
            events.append("inferred")
            return relative, rows

        def close(self):
            events.append("client_closed")

    class FakeBridge:
        def __init__(self, _config, *, commanding):
            assert commanding is False
            events.append("bridge_shadow")

        def connect(self):
            events.append("bridge_connected")

        def get_observation(self):
            return _observation()

        def disconnect(self):
            events.append("bridge_disconnected")

    monkeypatch.setattr("deployment.gento.shadow_infer.GentoPolicyClient", FakeClient)
    monkeypatch.setattr("deployment.gento.shadow_infer.GentoROSBridge", FakeBridge)

    result_path = run_shadow_infer_once(
        _runtime_config(),
        expected_checkpoint=checkpoint,
        output_dir=output_dir,
    )

    result = __import__("json").loads(result_path.read_text())
    assert result["safety_mode"] == "shadow_read_only_no_command_publishers"
    assert result["summary"]["shape"] == [50, 8]
    assert events == [
        "client_connected",
        "bridge_shadow",
        "bridge_connected",
        "inferred",
        "bridge_disconnected",
        "client_closed",
    ]


class _FakeClient:
    def __init__(self) -> None:
        self.calls = 0
        self.closed = False

    def infer(self, example):
        self.calls += 1
        relative = np.zeros((50, 8), dtype=np.float32)
        actions = [
            {name: float(index) for index, name in enumerate(RIGHT_ACTION_ORDER)}
            for _ in range(50)
        ]
        return relative, actions

    def close(self):
        self.closed = True


def test_chunk_planner_runs_inference_off_thread_and_emits_50_rows() -> None:
    client = _FakeClient()
    planner = ChunkPlanner(client, "task")
    planner.set_enabled(True)
    try:
        assert planner.poll(_observation()) is None
        deadline = __import__("time").monotonic() + 2
        actions = []
        while len(actions) < 50 and __import__("time").monotonic() < deadline:
            observation = _observation() if planner.needs_observation else None
            action = planner.poll(observation)
            if action is not None:
                actions.append(action)
        assert len(actions) == 50
        assert client.calls >= 1
    finally:
        planner.close()
    assert client.closed


def test_chunk_planner_prefetches_by_queue_depth_and_keeps_old_actions() -> None:
    class BlockingClient(_FakeClient):
        def __init__(self) -> None:
            super().__init__()
            self.started = Event()
            self.release = Event()

        def infer(self, example):
            self.started.set()
            assert self.release.wait(timeout=2)
            return super().infer(example)

    client = BlockingClient()
    planner = ChunkPlanner(
        client,
        "task",
        fps=50,
        replan_safety_steps=5,
        latency_ema_alpha=0.2,
    )
    planner.set_enabled(True)
    planner._update_latency_estimate(0.2)
    planner._actions.extend({"step": float(index)} for index in range(16))
    try:
        # 0.2 s * 50 Hz + 5 safety steps means prefetch at 15 remaining.
        assert planner.needs_observation is False
        assert planner.poll(None) == {"step": 0.0}
        assert planner.needs_observation is True

        # Submitting inference does not discard the old action queue.
        assert planner.poll(_observation()) == {"step": 1.0}
        assert client.started.wait(timeout=1)
        assert planner.poll(None) == {"step": 2.0}
        assert len(planner._actions) == 13
    finally:
        client.release.set()
        planner.close()


def test_chunk_planner_latency_estimate_is_an_ema() -> None:
    client = _FakeClient()
    planner = ChunkPlanner(client, "task", latency_ema_alpha=0.2)
    try:
        planner._update_latency_estimate(0.4)
        planner._update_latency_estimate(0.6)
        assert planner._latency_ema_s == pytest.approx(0.44)
    finally:
        planner.close()


def test_chunk_planner_ignores_failure_from_invalidated_request() -> None:
    client = _FakeClient()
    planner = ChunkPlanner(client, "task")
    planner.set_enabled(True)
    stale = Future()
    stale.set_exception(RuntimeError("old request failed"))
    planner._future = stale
    planner._future_generation = planner._generation
    planner._submitted_at = __import__("time").monotonic()
    planner.invalidate_actions()
    try:
        assert planner.poll(_observation()) is None
    finally:
        planner.close()
