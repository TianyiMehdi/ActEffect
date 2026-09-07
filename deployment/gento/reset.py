"""Gento return-to-home trajectory used between evaluation episodes."""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

ARM_JOINTS = tuple(
    [*(f"Joint{index}_L" for index in range(1, 8)), *(f"Joint{index}_R" for index in range(1, 8))]
)
BODY_JOINTS = ("waist_joint_1", "waist_joint_2", "waist_joint_3")
HEAD_JOINTS = ("Head_J1_Joint", "Head_J2_Joint")
GRIPPERS = ("gripper_L", "gripper_R")
JOINT_ALIASES = {
    "waist_lift": "waist_joint_1",
    "waist_pitch": "waist_joint_2",
    "waist_rotation": "waist_joint_3",
    "head_yaw": "Head_J1_Joint",
    "head_pan": "Head_J1_Joint",
    "head_pitch": "Head_J2_Joint",
    "head_tilt": "Head_J2_Joint",
}
LINEAR_JOINTS = {"waist_joint_1"}


@dataclass(frozen=True)
class ResetConfig:
    reset_time_s: float = 5.0
    step_dt_s: float = 0.02
    move_time_s: float | None = None
    joint_angle_unit: str = "rad"
    gripper_open_position: float = 0.0
    gripper_reset_positions: dict[str, float] = field(default_factory=dict)
    ee_position_randomize: dict[str, Any] | None = None
    fixed_reset_joint_positions: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.reset_time_s < 0 or self.step_dt_s <= 0:
            raise ValueError("reset_time_s must be non-negative and step_dt_s positive")
        if self.move_time_s is not None and self.move_time_s < 0:
            raise ValueError("move_time_s must be non-negative or null")
        if self.joint_angle_unit.lower() not in {"rad", "deg", "degree", "degrees"}:
            raise ValueError("joint_angle_unit must be rad or deg")
        if not 0.0 <= self.gripper_open_position <= 1.0:
            raise ValueError("gripper_open_position must be in [0, 1]")
        allowed = set(ARM_JOINTS) | set(BODY_JOINTS) | set(HEAD_JOINTS) | set(GRIPPERS)
        allowed |= set(JOINT_ALIASES)
        unknown = set(self.fixed_reset_joint_positions) - allowed
        if unknown:
            raise ValueError(f"unknown reset joint names: {sorted(unknown)}")
        for name, value in self.gripper_reset_positions.items():
            if name not in GRIPPERS or not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"invalid gripper reset target {name}={value}")

    @property
    def has_targets(self) -> bool:
        return bool(self.fixed_reset_joint_positions or self.gripper_reset_positions)

    def joint_targets(self) -> dict[str, float]:
        degrees = self.joint_angle_unit.lower() != "rad"
        targets: dict[str, float] = {}
        for source_name, source_value in self.fixed_reset_joint_positions.items():
            name = JOINT_ALIASES.get(source_name, source_name)
            if name in GRIPPERS:
                continue
            value = float(source_value)
            if degrees and name not in LINEAR_JOINTS:
                value = math.radians(value)
            if not math.isfinite(value):
                raise ValueError(f"reset target {source_name!r} must be finite")
            targets[name] = value
        return targets

    def gripper_targets(self) -> dict[str, float]:
        targets = {name: float(self.gripper_open_position) for name in GRIPPERS}
        targets.update({name: float(value) for name, value in self.gripper_reset_positions.items()})
        for name in GRIPPERS:
            if name in self.fixed_reset_joint_positions:
                targets[name] = float(self.fixed_reset_joint_positions[name])
        return targets


def reset_gento_to_pose(bridge: Any, config: ResetConfig) -> None:
    """Release grippers, then interpolate all configured joints to home."""
    if not bridge.commanding:
        raise RuntimeError("refusing to reset while command publication is disabled")
    if not config.has_targets:
        logger.warning("ResetConfig contains no targets; reset skipped")
        return

    started = time.perf_counter()
    grippers = config.gripper_targets()
    bridge.send_named_action(grippers)
    if grippers:
        time.sleep(0.3)

    targets = config.joint_targets()
    if config.ee_position_randomize and targets:
        from deployment.gento.reset_kinematics import randomize_ee_joint_targets

        targets = randomize_ee_joint_targets(targets, config.ee_position_randomize)

    current_state = bridge.get_robot_state()
    missing = [name for name in targets if name not in current_state]
    if missing:
        raise KeyError(f"reset targets are missing from robot feedback: {missing}")
    if targets:
        names = list(targets)
        current = np.asarray([current_state[name] for name in names], dtype=np.float64)
        goal = np.asarray([targets[name] for name in names], dtype=np.float64)
        max_diff = float(np.max(np.abs(goal - current)))
        min_steps = max(
            int(np.ceil(max_diff / bridge.config.max_joint_delta_per_step)) + 1,
            1,
        )
        timed_steps = (
            max(int(np.ceil(config.move_time_s / config.step_dt_s)), 1)
            if config.move_time_s
            else 1
        )
        steps = max(min_steps, timed_steps)
        logger.info(
            "Resetting Gento home: joints=%d steps=%d move=%.2fs max_diff=%.4f",
            len(names),
            steps,
            steps * config.step_dt_s,
            max_diff,
        )
        hold = bridge.get_robot_state()
        hold.update(grippers)
        for pose in np.linspace(current, goal, steps):
            action = dict(hold)
            action.update(dict(zip(names, pose, strict=True)))
            bridge.send_named_action(action)
            time.sleep(config.step_dt_s)

    remaining = config.reset_time_s - (time.perf_counter() - started)
    if remaining > 0:
        time.sleep(remaining)
    bridge.reset_command_history()
    logger.info("Gento home reset complete")
