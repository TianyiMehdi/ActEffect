"""Optional Cartesian right-arm randomization for Gento home reset."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

ARM_JOINTS = {
    "left": [f"Joint{index}_L" for index in range(1, 8)],
    "right": [f"Joint{index}_R" for index in range(1, 8)],
}
DEFAULT_EE_FRAMES = {"left": "flange_L", "right": "flange_R"}
DEFAULT_URDF_REL = Path("urdf/Gento_Sky/Gento_Sky.urdf")
MODEL_CACHE: dict[str, object] = {}


def _default_urdf_path() -> Path:
    candidates: list[Path] = []
    try:
        from ament_index_python.packages import get_package_share_directory

        candidates.append(Path(get_package_share_directory("marvin_description")) / DEFAULT_URDF_REL)
    except Exception:
        pass
    if os.environ.get("MARVIN_WS"):
        candidates.append(Path(os.environ["MARVIN_WS"]) / "marvin_description" / DEFAULT_URDF_REL)
    # Normal source-tree layout on the deployment workstation.  This fallback
    # also makes offline validation independent of ROS environment setup.
    candidates.append(
        Path(__file__).resolve().parents[3]
        / "gento_ros2_packages/marvin_description"
        / DEFAULT_URDF_REL
    )
    candidates.append(
        Path("/home/nvidia/gento_ros2_packages/marvin_description") / DEFAULT_URDF_REL
    )
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"Gento URDF not found; tried {[str(path) for path in candidates]}")


def _xyz(value, default: float) -> np.ndarray:
    if value is None:
        return np.full(3, default, dtype=np.float64)
    if isinstance(value, (int, float)):
        return np.full(3, float(value), dtype=np.float64)
    array = np.asarray(list(value), dtype=np.float64).reshape(-1)
    if array.size == 1:
        return np.full(3, float(array[0]), dtype=np.float64)
    if array.size != 3:
        raise ValueError(f"expected scalar or xyz triple, got {value!r}")
    return array


def _offset_bounds(spec: dict) -> tuple[np.ndarray, np.ndarray]:
    if spec.get("offset_min_m") is not None or spec.get("offset_max_m") is not None:
        low = _xyz(spec.get("offset_min_m"), -0.1)
        high = _xyz(spec.get("offset_max_m"), 0.1)
        return np.minimum(low, high), np.maximum(low, high)
    raw_range = spec.get("range_m", 0.1)
    if not isinstance(raw_range, (int, float)):
        values = list(raw_range)
        if len(values) == 3 and all(isinstance(value, (list, tuple)) and len(value) == 2 for value in values):
            low = np.asarray([value[0] for value in values], dtype=np.float64)
            high = np.asarray([value[1] for value in values], dtype=np.float64)
            return np.minimum(low, high), np.maximum(low, high)
    half = np.abs(_xyz(raw_range, 0.1))
    return -half, half


def _load_model(path: Path):
    import pinocchio as pin

    key = str(path)
    if key not in MODEL_CACHE:
        MODEL_CACHE[key] = pin.buildModelFromUrdf(key)
    return MODEL_CACHE[key]


def _set_joints(model, q: np.ndarray, targets: dict[str, float]) -> None:
    for name, value in targets.items():
        if model.existJointName(name):
            q[model.joints[model.getJointId(name)].idx_q] = float(value)


def _solve(
    model,
    data,
    q: np.ndarray,
    joint_names: list[str],
    frame_id: int,
    target,
) -> tuple[bool, float, float]:
    import pinocchio as pin

    q_indices = [model.joints[model.getJointId(name)].idx_q for name in joint_names]
    v_indices = [model.joints[model.getJointId(name)].idx_v for name in joint_names]
    position_error = orientation_error = float("inf")
    for _ in range(80):
        pin.framesForwardKinematics(model, data, q)
        pin.computeJointJacobians(model, data, q)
        error = pin.log6(data.oMf[frame_id].actInv(target))
        position_error = float(np.linalg.norm(error.linear))
        orientation_error = float(np.linalg.norm(error.angular))
        if position_error < 0.004 and orientation_error < 0.03:
            return True, position_error, orientation_error
        jacobian = pin.getFrameJacobian(model, data, frame_id, pin.LOCAL)[:, v_indices]
        delta = jacobian.T @ np.linalg.solve(
            jacobian @ jacobian.T + 0.05**2 * np.eye(6),
            error.vector,
        )
        peak = float(np.max(np.abs(delta)))
        if peak > 0.15:
            delta *= 0.15 / peak
        for index, q_index in enumerate(q_indices):
            q[q_index] = np.clip(
                q[q_index] + delta[index],
                model.lowerPositionLimit[q_index],
                model.upperPositionLimit[q_index],
            )
    return False, position_error, orientation_error


def randomize_ee_joint_targets(
    joint_targets: dict[str, float],
    spec: dict,
) -> dict[str, float]:
    """Apply gx-vla-compatible Cartesian jitter, falling back to fixed home."""
    arms = [str(arm).lower() for arm in spec.get("arms", ()) if str(arm).lower() in ARM_JOINTS]
    if not arms:
        return joint_targets
    try:
        import pinocchio as pin
    except ImportError:
        logger.warning("pinocchio is unavailable; using fixed reset targets")
        return joint_targets
    try:
        urdf = Path(spec["urdf_path"]).expanduser() if spec.get("urdf_path") else _default_urdf_path()
    except FileNotFoundError as error:
        logger.warning("%s; using fixed reset targets", error)
        return joint_targets

    low, high = _offset_bounds(spec)
    if not np.any(high > low):
        return joint_targets
    model = _load_model(urdf)
    data = model.createData()
    frames = {**DEFAULT_EE_FRAMES, **spec.get("ee_frames", {})}
    updated = dict(joint_targets)
    rng = np.random.default_rng()

    for arm in arms:
        names = ARM_JOINTS[arm]
        if any(name not in updated for name in names):
            logger.warning("%s reset arm is incomplete; using fixed targets", arm)
            continue
        frame_name = frames[arm]
        if not model.existFrame(frame_name):
            logger.warning("URDF has no frame %s; using fixed targets", frame_name)
            continue
        home = pin.neutral(model)
        _set_joints(model, home, updated)
        pin.framesForwardKinematics(model, data, home)
        frame_id = model.getFrameId(frame_name)
        home_pose = data.oMf[frame_id].copy()
        selected = None
        attempts = max(int(spec.get("max_attempts", 16)), 1)
        for attempt in range(attempts):
            offset = rng.uniform(low, high)
            q = home.copy()
            target = pin.SE3(home_pose.rotation, home_pose.translation + offset)
            success, position_error, orientation_error = _solve(
                model, data, q, names, frame_id, target
            )
            if success:
                selected = (q, offset, position_error, orientation_error, attempt + 1)
                break
        if selected is None:
            logger.warning("%s reset IK failed; using fixed targets", arm)
            continue
        q, offset, position_error, orientation_error, attempt = selected
        for name in names:
            updated[name] = float(q[model.joints[model.getJointId(name)].idx_q])
        logger.info(
            "%s EE reset jitter=%s try=%d residual=%.1fmm/%.3frad",
            arm,
            np.array2string(offset, precision=3),
            attempt,
            position_error * 1000,
            orientation_error,
        )
    return updated
