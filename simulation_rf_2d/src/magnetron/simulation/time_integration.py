"""Step-based coordination of simulation components."""

from math import isfinite
from typing import Callable


class SimulationStepper:
    """Advance components in order using a caller-supplied delta in seconds.

    Components receive the start time and delta for each step.
    """

    def __init__(self, *advance_components: Callable[[float, float], None]):
        self.time = 0.0
        self.steps = 0
        self._components = advance_components

    def step(self, delta: float) -> None:
        if not isfinite(delta) or delta <= 0:
            raise ValueError("Step delta must be finite and positive.")
        stop = self.time + delta
        if not isfinite(stop) or stop <= self.time:
            raise ValueError("Step delta cannot advance simulation time.")
        # Advance each component over the same interval before moving the clock.
        for advance in self._components:
            advance(self.time, delta)
        self.time = stop
        self.steps += 1


def integrate_time(
    duration: float,
    synchronization_interval: float,
    *advance_components: Callable[[float, float], None],
) -> None:
    """Advance legacy start/stop callbacks for a fixed duration."""
    if not isfinite(duration) or duration <= 0:
        raise ValueError("Duration must be finite and positive.")
    if not isfinite(synchronization_interval) or synchronization_interval <= 0:
        raise ValueError("Synchronization interval must be finite and positive.")

    def advance_interval(start, delta):
        for advance in advance_components:
            advance(start, start + delta)

    simulation = SimulationStepper(advance_interval)
    while simulation.time < duration:
        simulation.step(min(synchronization_interval, duration - simulation.time))
