"""Temporal units used by the released three-level SHSE protocol."""
from dataclasses import dataclass


@dataclass(frozen=True)
class GuidanceSchedule:
    window_steps: int = 20
    midpoint_steps: int = 10

    def __post_init__(self):
        if (self.window_steps, self.midpoint_steps) != (20, 10):
            raise ValueError("The validated SHSE protocol uses a 20-step window and a 10-step midpoint.")

    def window_start(self, step: int) -> int:
        return step - step % self.window_steps


METHODS = ("native", "shse_p", "shse_r")
