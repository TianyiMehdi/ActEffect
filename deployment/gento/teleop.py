"""VR intervention handling compatible with gx-vla's Gento evaluator."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TeleopConfig:
    enabled: bool = True
    unified_cmd_topic: str = "/teleop/unified_cmd"
    episode_event_topic: str = "/teleop/episode_event"
    episode_event_cooldown_s: float = 2.0
    release_debounce_steps: int = 10
    max_command_age_s: float = 0.25

    def __post_init__(self) -> None:
        if self.enabled and (not self.unified_cmd_topic or not self.episode_event_topic):
            raise ValueError("teleop topics must be non-empty")
        if self.episode_event_cooldown_s < 0 or self.max_command_age_s <= 0:
            raise ValueError("teleop timing values are invalid")
        if self.release_debounce_steps <= 0:
            raise ValueError("release_debounce_steps must be positive")


class TeleopTakeover:
    """Engage immediately and debounce release over consecutive inactive reads."""

    def __init__(self, release_steps: int = 10) -> None:
        self.release_steps = max(int(release_steps), 1)
        self._overlay: dict[str, float] = {}
        self._inactive = 0

    def reset(self) -> None:
        self._overlay.clear()
        self._inactive = 0

    def update(self, raw_overlay: dict[str, float]) -> dict[str, float]:
        if raw_overlay:
            self._overlay = dict(raw_overlay)
            self._inactive = 0
        elif self._overlay:
            self._inactive += 1
            if self._inactive >= self.release_steps:
                self.reset()
        return dict(self._overlay)
