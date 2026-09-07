"""Optional smoothing for denormalized Gento joint targets."""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass(frozen=True)
class ActionSmoothingConfig:
    enabled: bool = False
    ema_alpha: float | None = None
    boundary_blend_steps: int = 0
    boundary_blend_curve: str = "smoothstep"
    excluded_action_names: tuple[str, ...] = field(
        default_factory=lambda: ("gripper_L", "gripper_R", "base.vx", "base.wz")
    )

    def __post_init__(self) -> None:
        if self.ema_alpha is not None and not 0.0 < self.ema_alpha <= 1.0:
            raise ValueError("ema_alpha must be in (0, 1] or null")
        if self.boundary_blend_steps < 0 or self.boundary_blend_steps == 1:
            raise ValueError("boundary_blend_steps must be 0 or at least 2")
        if self.boundary_blend_curve not in {"linear", "smoothstep"}:
            raise ValueError("boundary_blend_curve must be 'linear' or 'smoothstep'")


class ActionSmoother:
    """Match gx-vla's causal EMA and new-chunk boundary blending."""

    def __init__(self, config: ActionSmoothingConfig) -> None:
        self.config = config
        self._excluded = set(config.excluded_action_names)
        self._previous: dict[str, float] = {}
        self._boundary_offsets: dict[str, float] = {}
        self._boundary_step: int | None = None

    def reset(self) -> None:
        self._previous.clear()
        self._boundary_offsets.clear()
        self._boundary_step = None

    def _included(self, name: str, value: object) -> bool:
        if name in self._excluded:
            return False
        try:
            return math.isfinite(float(value))
        except (TypeError, ValueError):
            return False

    def update_last_action(self, action: dict[str, float]) -> None:
        if not self.config.enabled:
            return
        for name, value in action.items():
            if self._included(name, value):
                self._previous[name] = float(value)

    def _start_boundary_blend(self, action: dict[str, float]) -> None:
        if self.config.boundary_blend_steps <= 0 or not self._previous:
            self._boundary_offsets.clear()
            self._boundary_step = None
            return
        self._boundary_offsets = {
            name: self._previous[name] - float(value)
            for name, value in action.items()
            if name in self._previous and self._included(name, value)
        }
        self._boundary_step = 0 if self._boundary_offsets else None

    def _retention(self) -> float:
        assert self._boundary_step is not None
        progress = min(
            self._boundary_step / (self.config.boundary_blend_steps - 1),
            1.0,
        )
        if self.config.boundary_blend_curve == "smoothstep":
            progress = progress * progress * (3.0 - 2.0 * progress)
        return 1.0 - progress

    def __call__(
        self,
        action: dict[str, float],
        *,
        chunk_start: bool = False,
    ) -> dict[str, float]:
        if not self.config.enabled:
            return dict(action)
        if chunk_start:
            self._start_boundary_blend(action)

        output = dict(action)
        retention = self._retention() if self._boundary_step is not None else 0.0
        for name, raw_value in action.items():
            if not self._included(name, raw_value):
                continue
            value = float(raw_value)
            if self._boundary_step is not None and name in self._boundary_offsets:
                value += retention * self._boundary_offsets[name]
            previous = self._previous.get(name)
            if self.config.ema_alpha is not None and previous is not None:
                value = previous + self.config.ema_alpha * (value - previous)
            output[name] = value
            self._previous[name] = value

        if self._boundary_step is not None:
            self._boundary_step += 1
            if self._boundary_step >= self.config.boundary_blend_steps:
                self._boundary_offsets.clear()
                self._boundary_step = None
        return output
