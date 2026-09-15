"""Standalone 50 Hz Gento evaluation loop for a StarVLA policy server."""

from __future__ import annotations

import argparse
import json
import logging
import math
import select
import sys
import termios
import time
import tty
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from deployment.gento.action_smoothing import ActionSmoother
from deployment.gento.config import GentoConfig, load_config
from deployment.gento.policy_client import GentoPolicyClient, build_example
from deployment.gento.reset import reset_gento_to_pose
from deployment.gento.ros_bridge import GentoROSBridge, RIGHT_JOINTS
from deployment.gento.teleop import TeleopTakeover

logger = logging.getLogger(__name__)


def save_observation_snapshot(observation: dict[str, Any], directory: Path) -> None:
    """Save the first cropped RGB views and ordered raw state for inspection."""
    import cv2

    from deployment.gento.policy_client import CAMERA_ORDER, STATE_ORDER

    directory.mkdir(parents=True, exist_ok=True)
    for name in CAMERA_ORDER:
        rgb = np.asarray(observation[name])
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if not cv2.imwrite(str(directory / f"{name}.png"), bgr):
            raise OSError(f"failed to save camera snapshot {name!r}")
    state = {name: float(observation[name]) for name in STATE_ORDER}
    (directory / "state.json").write_text(
        json.dumps(state, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


class ChunkPlanner:
    """Run inference off the 50 Hz control thread and reject obsolete results."""

    def __init__(
        self,
        client: GentoPolicyClient,
        task: str,
        *,
        fps: float = 50,
        replan_safety_steps: int = 5,
        latency_ema_alpha: float = 0.2,
        max_inference_latency_s: float = 0.9,
    ) -> None:
        self._client = client
        self._task = task
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gento-policy")
        self._future: Future | None = None
        self._future_generation: int | None = None
        self._actions: deque[dict[str, float]] = deque()
        self._generation = 0
        self._submitted_at: float | None = None
        self._fps = float(fps)
        self._replan_safety_steps = int(replan_safety_steps)
        self._latency_ema_alpha = float(latency_ema_alpha)
        self._latency_ema_s: float | None = None
        self._max_inference_latency_s = float(max_inference_latency_s)
        self._chunk_start = False
        self._has_received_chunk = False
        self._starvation_reported = False
        self.enabled = False

    def set_enabled(self, enabled: bool) -> None:
        if self.enabled == enabled:
            return
        self._generation += 1
        self._actions.clear()
        self._chunk_start = False
        self._has_received_chunk = False
        self._starvation_reported = False
        self.enabled = enabled

    def invalidate_actions(self) -> None:
        """Drop actions planned before a reset or intervention state change."""
        self._generation += 1
        self._actions.clear()
        self._chunk_start = False
        self._has_received_chunk = False
        self._starvation_reported = False

    def _update_latency_estimate(self, latency_s: float) -> None:
        if self._latency_ema_s is None:
            self._latency_ema_s = float(latency_s)
            return
        alpha = self._latency_ema_alpha
        self._latency_ema_s = (
            (1.0 - alpha) * self._latency_ema_s + alpha * float(latency_s)
        )

    @property
    def _prefetch_threshold_steps(self) -> int:
        if self._latency_ema_s is None:
            return 0
        inference_steps = math.ceil(self._latency_ema_s * self._fps)
        return inference_steps + self._replan_safety_steps

    def _should_prefetch(self) -> bool:
        if not self.enabled or self._future is not None:
            return False
        if not self._actions:
            return True
        return len(self._actions) <= self._prefetch_threshold_steps

    def poll(self, observation: dict[str, Any] | None) -> dict[str, float] | None:
        self._chunk_start = False
        if (
            self.enabled
            and self._future is not None
            and not self._future.done()
            and self._future_generation == self._generation
            and self._submitted_at is not None
            and time.monotonic() - self._submitted_at > self._max_inference_latency_s
        ):
            raise TimeoutError(
                f"inference exceeded {self._max_inference_latency_s:.3f}s freshness limit"
            )
        if self._future is not None and self._future.done():
            future = self._future
            generation = self._future_generation
            submitted_at = self._submitted_at
            self._future = None
            self._future_generation = None
            self._submitted_at = None
            try:
                relative, actions = future.result()
            except BaseException:
                if generation == self._generation:
                    raise
                logger.info("Ignoring failure from an invalidated inference request")
                relative = actions = None
            if self.enabled and generation == self._generation:
                if relative is None or actions is None:
                    raise RuntimeError("current inference request returned no actions")
                if submitted_at is None:
                    raise RuntimeError("planner lost the inference submission timestamp")
                latency = time.monotonic() - submitted_at
                if latency > self._max_inference_latency_s:
                    raise TimeoutError(
                        f"inference result is too stale ({latency:.3f}s > "
                        f"{self._max_inference_latency_s:.3f}s)"
                    )
                self._update_latency_estimate(latency)
                skip = max(0, int(latency * self._fps))
                if skip >= len(actions):
                    raise TimeoutError(
                        f"inference consumed the complete {len(actions) / self._fps:.3f}s horizon"
                    )
                self._actions.clear()
                self._actions.extend(actions[skip:])
                self._chunk_start = True
                self._has_received_chunk = True
                self._starvation_reported = False
                logger.info(
                    "New action chunk: latency=%.3fs skipped=%d remaining=%d "
                    "latency_ema=%.3fs prefetch_at=%d joint rel max=%.4frad "
                    "gripper=[%.1f, %.1f]",
                    latency,
                    skip,
                    len(self._actions),
                    self._latency_ema_s,
                    self._prefetch_threshold_steps,
                    float(np.max(np.abs(relative[:, :7]))),
                    float(relative[:, 7].min()),
                    float(relative[:, 7].max()),
                )

        if not self.enabled:
            return None
        if self._should_prefetch():
            # A future may have completed at the top of this same poll call. In
            # that case the caller could not know an observation was needed;
            # keep executing the fresh chunk and submit on the next 50 Hz tick.
            if observation is not None:
                example = build_example(observation, self._task)
                generation = self._generation
                self._future_generation = generation
                self._submitted_at = time.monotonic()
                self._future = self._executor.submit(self._client.infer, example)
        if self._actions:
            return self._actions.popleft()
        if (
            self._future is not None
            and self._has_received_chunk
            and not self._starvation_reported
        ):
            self._starvation_reported = True
            logger.warning(
                "Action queue starved while inference is pending; holding feedback position"
            )
        return None

    @property
    def needs_observation(self) -> bool:
        return self._should_prefetch()

    @property
    def chunk_start(self) -> bool:
        return self._chunk_start

    def close(self) -> None:
        self.set_enabled(False)
        self._executor.shutdown(wait=True, cancel_futures=True)
        self._client.close()


class TerminalKeys:
    """Non-blocking one-character keyboard input with terminal restoration."""

    def __init__(self) -> None:
        self._fd: int | None = None
        self._settings = None

    def __enter__(self) -> "TerminalKeys":
        if sys.stdin.isatty():
            self._fd = sys.stdin.fileno()
            self._settings = termios.tcgetattr(self._fd)
            tty.setcbreak(self._fd)
        return self

    def read(self) -> str | None:
        if self._fd is None:
            return None
        readable, _, _ = select.select([sys.stdin], [], [], 0)
        if not readable:
            return None
        first = sys.stdin.read(1)
        if first != "\x1b":
            return first
        readable, _, _ = select.select([sys.stdin], [], [], 0.03)
        if not readable:
            return "escape"
        second = sys.stdin.read(1)
        if second != "[":
            return "escape"
        readable, _, _ = select.select([sys.stdin], [], [], 0.03)
        if not readable:
            return "escape"
        return {"C": "right", "D": "left"}.get(sys.stdin.read(1))

    def __exit__(self, *_args) -> None:
        if self._fd is not None and self._settings is not None:
            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._settings)


def run(
    config: GentoConfig,
    *,
    commanding: bool,
    start_enabled: bool = False,
    expected_checkpoint: str | Path | None = None,
    snapshot_dir: Path | None = None,
) -> None:
    """Connect to the policy first, then run the ROS2 control/shadow loop."""
    if commanding and start_enabled:
        raise ValueError("commanding mode must start OFF and be enabled manually with S")
    if commanding and expected_checkpoint is None:
        raise ValueError("commanding mode requires --expected-checkpoint")

    client = GentoPolicyClient(
        config.host,
        config.port,
        config.unnorm_key,
        connect_timeout=config.startup_timeout_s,
        request_timeout=config.request_timeout_s,
        expected_checkpoint=expected_checkpoint,
    )
    planner = ChunkPlanner(
        client,
        config.task,
        fps=config.fps,
        replan_safety_steps=config.replan_safety_steps,
        latency_ema_alpha=config.latency_ema_alpha,
        max_inference_latency_s=config.max_inference_latency_s,
    )
    bridge = GentoROSBridge(config, commanding=commanding)
    smoother = (
        ActionSmoother(config.action_smoothing)
        if config.action_smoothing.enabled
        else None
    )
    takeover = TeleopTakeover(
        config.teleop.release_debounce_steps
        if config.teleop is not None
        else 10
    )
    snapshot_saved = False
    previous_policy_overridden = False
    try:
        bridge.connect()
        if config.reset is not None and config.reset.has_targets:
            if commanding:
                planner.set_enabled(False)
                reset_gento_to_pose(bridge, config.reset)
            else:
                logger.info("Shadow mode: startup home reset intentionally not published")
        planner.set_enabled(start_enabled)
        logger.info(
            "%s mode. Policy starts %s. S toggles; Left/Right/R reset; Q/Esc exits.",
            "COMMANDING" if commanding else "SHADOW",
            "ON" if start_enabled else "OFF",
        )
        period = 1.0 / config.fps
        episode_started_at = time.monotonic()
        with TerminalKeys() as keyboard:
            while True:
                started = time.perf_counter()
                key = keyboard.read()
                if key in ("q", "Q", "escape"):
                    break
                if key in ("s", "S"):
                    planner.set_enabled(not planner.enabled)
                    if smoother is not None:
                        smoother.reset()
                    logger.info("Policy %s", "ON" if planner.enabled else "OFF")

                episode_event = bridge.consume_episode_event()
                if episode_event is not None:
                    key = "right" if episode_event == "save" else "left"
                timed_out = (
                    config.episode_time_s is not None
                    and time.monotonic() - episode_started_at >= config.episode_time_s
                )
                if key in ("left", "right", "r", "R") or timed_out:
                    semantics = (
                        "save"
                        if key == "right"
                        else "discard"
                        if key == "left"
                        else "manual"
                        if not timed_out
                        else "timeout"
                    )
                    planner.set_enabled(False)
                    takeover.reset()
                    previous_policy_overridden = False
                    if smoother is not None:
                        smoother.reset()
                    logger.info("Episode end/reset requested (%s); policy is OFF", semantics)
                    if commanding and config.reset is not None and config.reset.has_targets:
                        reset_gento_to_pose(bridge, config.reset)
                    elif commanding:
                        logger.warning("Reset requested but no ResetConfig targets are available")
                    else:
                        logger.info("Shadow mode: reset command was not published")
                    episode_started_at = time.monotonic()
                    continue

                try:
                    raw_overlay = bridge.get_teleop_overlay()
                    overlay = takeover.update(raw_overlay)
                    policy_overridden = any(name in overlay for name in RIGHT_JOINTS)
                    if policy_overridden != previous_policy_overridden:
                        planner.invalidate_actions()
                        if smoother is not None:
                            smoother.reset()
                        logger.info(
                            "Right-arm VR intervention %s; policy queue invalidated",
                            "ON" if policy_overridden else "OFF",
                        )
                    previous_policy_overridden = policy_overridden

                    observation = (
                        bridge.get_observation()
                        if planner.needs_observation and not policy_overridden
                        else None
                    )
                    if observation is not None and snapshot_dir is not None and not snapshot_saved:
                        save_observation_snapshot(observation, snapshot_dir)
                        snapshot_saved = True
                        logger.info("Saved first policy observation to %s", snapshot_dir)
                    action = planner.poll(observation) if not policy_overridden else None
                    if action is not None:
                        if smoother is not None:
                            action = smoother(action, chunk_start=planner.chunk_start)
                        if commanding:
                            sent = bridge.send_policy_action(action, overlay)
                            if smoother is not None:
                                smoother.update_last_action(sent)
                    elif commanding:
                        sent = bridge.hold(overlay)
                        if smoother is not None:
                            smoother.update_last_action(sent)
                except Exception:
                    planner.set_enabled(False)
                    takeover.reset()
                    previous_policy_overridden = False
                    if smoother is not None:
                        smoother.reset()
                    logger.exception("Policy/robot error; policy switched OFF")
                    if commanding:
                        try:
                            bridge.hold()
                        except Exception:
                            logger.exception("Failed to publish feedback hold")

                remaining = period - (time.perf_counter() - started)
                if remaining > 0:
                    time.sleep(remaining)
    finally:
        try:
            planner.close()
        finally:
            if smoother is not None:
                smoother.reset()
            if commanding:
                try:
                    bridge.hold()
                except Exception:
                    logger.exception("Failed to publish final feedback hold")
            bridge.disconnect()


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-c", "--config", required=True, type=Path)
    parser.add_argument(
        "--enable-commanding",
        action="store_true",
        help="Allow ROS action publication. Policy still starts OFF until S is pressed.",
    )
    parser.add_argument(
        "--start-enabled",
        action="store_true",
        help="Start inference immediately in shadow mode; rejected with --enable-commanding.",
    )
    parser.add_argument("--host", default=None, help="Override the YAML model-server host")
    parser.add_argument("--port", type=int, default=None, help="Override the YAML model-server port")
    parser.add_argument(
        "--expected-checkpoint",
        type=Path,
        default=None,
        help="Require the server handshake to advertise this exact checkpoint.",
    )
    parser.add_argument(
        "--snapshot-dir",
        type=Path,
        default=None,
        help="Save the first cropped camera views and ordered raw state here.",
    )
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    config = load_config(args.config)
    if args.host is not None or args.port is not None:
        values = dict(config.__dict__)
        if args.host is not None:
            values["host"] = args.host
        if args.port is not None:
            values["port"] = args.port
        config = GentoConfig(**values)
    run(
        config,
        commanding=args.enable_commanding,
        start_enabled=args.start_enabled,
        expected_checkpoint=args.expected_checkpoint,
        snapshot_dir=args.snapshot_dir,
    )


if __name__ == "__main__":
    main()
