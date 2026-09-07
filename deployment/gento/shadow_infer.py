"""Run exactly one real-observation inference without creating command publishers."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from deployment.gento.config import GentoConfig, load_config
from deployment.gento.eval import save_observation_snapshot
from deployment.gento.policy_client import GentoPolicyClient, build_example
from deployment.gento.ros_bridge import GentoROSBridge

STARVLA_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = Path(__file__).resolve().parent / "config/gento_insert_usb.yaml"
DEFAULT_CHECKPOINT = (
    STARVLA_ROOT
    / "playground/checkpoints/x1-300/final_model/pytorch_model.pt"
)


def _action_summary(
    relative: np.ndarray,
    absolute_rows: list[dict[str, float]],
) -> dict[str, Any]:
    absolute = np.asarray([list(row.values()) for row in absolute_rows], dtype=np.float32)
    return {
        "shape": list(relative.shape),
        "relative_joint_min": relative[:, :7].min(axis=0).tolist(),
        "relative_joint_max": relative[:, :7].max(axis=0).tolist(),
        "max_abs_relative_joint": float(np.max(np.abs(relative[:, :7]))),
        "max_adjacent_absolute_joint_jump": float(
            np.max(np.abs(np.diff(absolute[:, :7], axis=0)))
        ),
        "gripper_min": float(relative[:, 7].min()),
        "gripper_max": float(relative[:, 7].max()),
    }


def run_once(
    config: GentoConfig,
    *,
    expected_checkpoint: Path,
    output_dir: Path,
) -> Path:
    """Subscribe, capture one observation, infer once, save results, and exit.

    The bridge is hard-coded to ``commanding=False``. This function never creates
    ROS command publishers and never calls reset, hold, or send-action methods.
    """
    expected_checkpoint = expected_checkpoint.expanduser().resolve()
    if not expected_checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint not found: {expected_checkpoint}")

    client = GentoPolicyClient(
        config.host,
        config.port,
        config.unnorm_key,
        connect_timeout=config.startup_timeout_s,
        request_timeout=config.request_timeout_s,
        expected_checkpoint=expected_checkpoint,
    )
    bridge = GentoROSBridge(config, commanding=False)
    try:
        bridge.connect()
        observation = bridge.get_observation()
        output_dir.mkdir(parents=True, exist_ok=True)
        save_observation_snapshot(observation, output_dir)
        relative, absolute_rows = client.infer(build_example(observation, config.task))
        result = {
            "safety_mode": "shadow_read_only_no_command_publishers",
            "checkpoint": str(expected_checkpoint),
            "server_metadata": client.metadata,
            "summary": _action_summary(relative, absolute_rows),
            "relative_actions": relative.tolist(),
            "absolute_actions": absolute_rows,
        }
        result_path = output_dir / "inference.json"
        result_path.write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return result_path
    finally:
        try:
            bridge.disconnect()
        finally:
            client.close()


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-c", "--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--expected-checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help="Reject a policy server advertising any other checkpoint.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/tmp/gento_starvla_shadow_once"),
    )
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    result_path = run_once(
        load_config(args.config),
        expected_checkpoint=args.expected_checkpoint,
        output_dir=args.output_dir,
    )
    logging.info("Read-only inference saved to %s", result_path)


if __name__ == "__main__":
    main()
