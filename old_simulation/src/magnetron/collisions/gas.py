"""Ideal neutral argon gas properties."""

from dataclasses import dataclass
from math import isfinite

from ..constants import BOLTZMANN_CONSTANT


@dataclass
class ArgonGas:
    """Ideal argon gas specified by pressure and temperature in SI units."""
    pressure_pa: float = 1.0
    temperature_k: float = 300.0

    def number_density(self) -> float:
        """Return the ideal-gas number density in particles per cubic metre."""
        if not all(isfinite(x) and x > 0 for x in (self.pressure_pa, self.temperature_k)):
            raise ValueError("Pressure and temperature must be positive.")

        return self.pressure_pa / (BOLTZMANN_CONSTANT * self.temperature_k)
