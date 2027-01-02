"""Electron–argon collision rates, optical depth and PIC collision outcomes."""

from dataclasses import dataclass
from hashlib import sha256
from importlib.resources import files

import numpy as np

from ..constants import ARGON_ATOMIC_MASS, ELECTRON_MASS, ELEMENTARY_CHARGE
from .kinematics import _energy_ev, _random_direction

ARGON_ION_MASS_KG = ARGON_ATOMIC_MASS - ELECTRON_MASS
OUT_OF_RANGE_POLICY = "zero outside each table; record active channels outside coverage"


@dataclass(frozen=True)
class RateSample:
    """Per-channel collision rates and cross-section coverage flags."""

    rates_per_s: np.ndarray
    outside_coverage: tuple[str, ...]
    out_of_range_policy: str = OUT_OF_RANGE_POLICY

    @property
    def total_per_s(self):
        return float(self.rates_per_s.sum())


@dataclass(frozen=True)
class OpticalDepthStep:
    """Unconsumed optical depth and event position as an interval fraction."""

    remaining_depth: float
    event_fraction: float | None


@dataclass(frozen=True)
class CollisionProduct:
    """Weighted particle born at the collision in SI units."""

    species: str
    position_m: np.ndarray
    velocity_m_per_s: np.ndarray
    time_s: float
    weight: float
    parent_id: int


@dataclass(frozen=True)
class ElectronCollision:
    """Electron collision outcome and per-particle energy ledger in eV."""

    time_s: float
    position_m: np.ndarray
    parent_id: int
    weight: float
    channel: str
    kind: str
    incident_energy_ev: float
    electron_velocity_m_per_s: np.ndarray
    products: tuple[CollisionProduct, ...]
    threshold_loss_ev: float
    neutral_recoil_energy_ev: float
    outside_coverage: tuple[str, ...]
    out_of_range_policy: str


def bundled_argon_provenance():
    """Return identity and SHA-256 of the bundled LXCat Biagi-v7.1 file."""
    source = files("magnetron").joinpath("data", "argon_biagi_v7.1.txt")
    return {
        "dataset": "LXCat Biagi-v7.1, retrieved 2026-11-25",
        "file": "argon_biagi_v7.1.txt",
        "sha256": sha256(source.read_bytes()).hexdigest(),
        "out_of_range_policy": OUT_OF_RANGE_POLICY,
    }


def electron_argon_rates(data, gas_density_per_m3, velocity_m_per_s):
    """Evaluate n*sigma*v for each channel, including threshold and range checks.

    The neutral target is stationary in this model. Elastic uses the tabulated
    momentum-transfer cross section as an isotropic total cross section.
    """
    velocity = np.asarray(velocity_m_per_s, dtype=float)

    if velocity.shape != (3,) or not np.isfinite(velocity).all():
        raise ValueError("velocity must contain three finite components")
    if not np.isfinite(gas_density_per_m3) or gas_density_per_m3 < 0:
        raise ValueError("gas density must be finite and nonnegative")

    speed = float(np.linalg.norm(velocity))
    energy = _energy_ev(velocity)

    # Thresholds use relative (center-of-mass) energy; the tables are sampled
    # at the incident electron's laboratory-frame energy below.
    center_energy = energy * ARGON_ATOMIC_MASS / (ARGON_ATOMIC_MASS + ELECTRON_MASS)
    channels = [
        ("elastic", data.elastic, 0.0),
        *((channel.name, channel.cross_section, channel.threshold_ev)
          for channel in data.excitations),
        ("ionization", data.ionization, data.ionization_threshold_ev),
    ]
    rates = []
    outside = []

    for name, table, threshold in channels:
        if center_energy < threshold:
            rates.append(0.0)
            continue
        # Record only energetically accessible channels outside their tables.
        if energy < table.energy_ev[0] or energy > table.energy_ev[-1]:
            outside.append(name)
        rates.append(gas_density_per_m3 * table.get(energy) * speed)

    return RateSample(np.asarray(rates), tuple(outside))


def advance_optical_depth(remaining_depth, duration_s, start_rate_per_s, end_rate_per_s):
    """Advance a linearly varying total rate and return the first event fraction.

    Integrate the trapezoidal rate over the interval. On an event, the caller
    advances particles to the returned fraction, selects a channel using rates
    evaluated at that event, and samples a fresh exponential optical depth.
    With no event, carry remaining_depth into the next field step.
    """
    values = (remaining_depth, duration_s, start_rate_per_s, end_rate_per_s)
    if not all(np.isfinite(value) for value in values):
        raise ValueError("optical depth, duration and rates must be finite")
    if remaining_depth < 0 or duration_s < 0 or start_rate_per_s < 0 or end_rate_per_s < 0:
        raise ValueError("optical depth, duration and rates must be nonnegative")

    integrated = duration_s * (start_rate_per_s + end_rate_per_s) / 2
    if integrated == 0 or remaining_depth > integrated:
        return OpticalDepthStep(remaining_depth - integrated, None)
    if remaining_depth == 0:
        return OpticalDepthStep(0.0, 0.0)

    # Stable quadratic solution for integral from 0 to fraction = remaining depth.
    target = remaining_depth / duration_s
    discriminant = start_rate_per_s**2 + 2 * (end_rate_per_s - start_rate_per_s) * target
    fraction = 2 * target / (start_rate_per_s + np.sqrt(max(0.0, discriminant)))
    return OpticalDepthStep(0.0, float(np.clip(fraction, 0.0, 1.0)))


def collide_electron(data, gas_density_per_m3, velocity_m_per_s, position_m,
                     time_s, weight, parent_id, rng):
    """Select a channel and return momentum- and energy-accounted products.

    Neutral Ar starts at rest. Scattering is isotropic in the center-of-mass
    frame. Ionization shares available center-of-mass kinetic energy equally
    between two electrons emitted in opposite directions. The ion receives the
    center-of-mass velocity. Excitation and elastic collisions return the
    neutral recoil energy to the energy ledger.
    """
    velocity = np.asarray(velocity_m_per_s, dtype=float)
    position = np.asarray(position_m, dtype=float)

    if position.shape != (2,) or not np.isfinite(position).all():
        raise ValueError("position must contain two finite components")
    if not np.isfinite(time_s) or time_s < 0 or not np.isfinite(weight) or weight <= 0:
        raise ValueError("time must be nonnegative and weight must be positive")
    if isinstance(parent_id, bool) or not isinstance(parent_id, (int, np.integer)) or parent_id < 0:
        raise ValueError("parent_id must be a nonnegative integer")

    sample = electron_argon_rates(data, gas_density_per_m3, velocity)
    if sample.total_per_s <= 0:
        raise ValueError("no collision channel has a positive rate")

    index = int(rng.choice(len(sample.rates_per_s), p=sample.rates_per_s / sample.total_per_s))
    incident_energy = _energy_ev(velocity)
    total_mass = ARGON_ATOMIC_MASS + ELECTRON_MASS
    center_velocity = ELECTRON_MASS * velocity / total_mass
    relative_energy_ev = incident_energy * ARGON_ATOMIC_MASS / total_mass
    products = ()
    recoil = 0.0

    if index == 0:
        kind, name, threshold = "elastic", "elastic", 0.0
    elif index <= len(data.excitations):
        channel = data.excitations[index - 1]
        kind, name, threshold = "excitation", channel.name, channel.threshold_ev
    else:
        kind, name, threshold = "ionization", "ionization", data.ionization_threshold_ev

    # Remove the internal-energy threshold before distributing kinetic energy
    # in the center-of-mass frame, then transform velocities back to the lab.
    available_j = max(0.0, relative_energy_ev - threshold) * ELEMENTARY_CHARGE
    direction = _random_direction(rng)

    if kind == "ionization":
        # Opposite electron momenta cancel; the ion carries no relative momentum.
        speed = np.sqrt(available_j / ELECTRON_MASS)
        outgoing = center_velocity + speed * direction
        secondary = center_velocity - speed * direction
        products = (
            CollisionProduct("electron", position.copy(), secondary, time_s, weight, parent_id),
            CollisionProduct("argon_ion", position.copy(), center_velocity.copy(), time_s, weight, parent_id),
        )
    else:
        # Two-body relative motion sets both outgoing electron and neutral recoil.
        reduced_mass = ELECTRON_MASS * ARGON_ATOMIC_MASS / total_mass
        relative_speed = np.sqrt(2 * available_j / reduced_mass)
        outgoing = center_velocity + relative_speed * ARGON_ATOMIC_MASS / total_mass * direction
        neutral_velocity = center_velocity - relative_speed * ELECTRON_MASS / total_mass * direction
        recoil = 0.5 * ARGON_ATOMIC_MASS * np.dot(neutral_velocity, neutral_velocity) / ELEMENTARY_CHARGE

    return ElectronCollision(
        time_s, position.copy(), int(parent_id), float(weight), name, kind,
        incident_energy, outgoing, products, threshold, float(recoil),
        sample.outside_coverage, sample.out_of_range_policy,
    )
