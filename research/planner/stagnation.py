"""Stagnation detection with hysteresis cooldown to avoid subgoal oscillation."""
from __future__ import annotations

from collections import deque


class ProgressMonitor:
    """Detect consecutive subgoal progress stagnation after an optional switch cooldown."""

    def __init__(self, window: int = 20, min_progress: float = 0.015, cooldown_steps: int = 15):
        if window < 2:
            raise ValueError("window must be at least 2")
        self.distances: deque[float] = deque(maxlen=window)
        self.min_progress = float(min_progress)
        self.cooldown_steps = int(cooldown_steps)
        self._cooldown_left = 0

    def update(self, distance_to_subgoal: float) -> bool:
        if self._cooldown_left > 0:
            self._cooldown_left -= 1
            return False
        self.distances.append(float(distance_to_subgoal))
        if len(self.distances) < self.distances.maxlen:
            return False
        progress = self.distances[0] - self.distances[-1]
        return progress < self.min_progress

    def notify_switch(self) -> None:
        self.distances.clear()
        self._cooldown_left = self.cooldown_steps

    def reset(self) -> None:
        self.distances.clear()
        self._cooldown_left = 0
