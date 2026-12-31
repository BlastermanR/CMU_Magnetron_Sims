"""Shared electron energy and isotropic scattering calculations."""

import numpy as np

from ..constants import ELECTRON_MASS, ELEMENTARY_CHARGE


def _energy_ev(velocity: np.ndarray) -> float:
    """Convert electron kinetic energy from joules to electronvolts."""
    speed = np.linalg.norm(velocity)
    return float(0.5 * ELECTRON_MASS * speed**2 / ELEMENTARY_CHARGE)


def _random_direction(rng: np.random.Generator) -> np.ndarray:
    """Sample a unit vector uniformly over the sphere."""
    # Uniform cos(theta), rather than uniform theta, avoids polar clustering.
    z = rng.uniform(-1.0, 1.0)
    phi = rng.uniform(0.0, 2.0 * np.pi)
    radius = np.sqrt(1.0 - z**2)

    return np.array(
        [
            radius * np.cos(phi),
            radius * np.sin(phi),
            z,
        ]
    )


def _velocity_from_energy(energy_ev: float, direction: np.ndarray) -> np.ndarray:
    """Return an electron velocity for an energy and unit direction."""
    energy_ev = max(0.0, energy_ev)
    speed = np.sqrt(2.0 * energy_ev * ELEMENTARY_CHARGE / ELECTRON_MASS)
    return speed * direction


