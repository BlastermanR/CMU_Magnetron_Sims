"""Ar+–Ar collision rates and collision-conditioned neutral sampling."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from numpy.polynomial.hermite import hermgauss

from ..constants import ARGON_ATOMIC_MASS, BOLTZMANN_CONSTANT, ELECTRON_MASS, ELEMENTARY_CHARGE
from .cross_sections import CrossSectionTable
from .kinematics import _random_direction

ION_MASS_KG = ARGON_ATOMIC_MASS - ELECTRON_MASS
REDUCED_MASS_KG = ION_MASS_KG * ARGON_ATOMIC_MASS / (ION_MASS_KG + ARGON_ATOMIC_MASS)
COVERAGE_POLICY = "zero outside each tabulated range; report sampled out-of-range channels"


@dataclass(frozen=True)
class IonArgonData:
    """Separate integral cross sections versus center-of-mass energy in eV.

    elastic_isotropic and charge_exchange must be a consistent, non-overlapping
    decomposition. Each tabulated cross section is in square metres.
    """

    elastic_isotropic: CrossSectionTable
    charge_exchange: CrossSectionTable
    source: str
    version: str
    data_sha256: str
    energy_convention: str = "center_of_mass_ev"


def load_ion_argon_data(path):
    """Load explicitly supplied tables and their source from a UTF-8 JSON file.

    Required keys are source, version, energy_convention, decomposition,
    elastic_isotropic and charge_exchange. Each process contains energy_ev and
    sigma_m2 arrays. The decomposition value must be
    'isotropic_plus_backscatter' and energy_convention 'center_of_mass_ev'.
    """
    path = Path(path)
    raw = path.read_bytes()
    data = json.loads(raw.decode("utf-8-sig"))
    required = {
        "source", "version", "energy_convention", "decomposition",
        "elastic_isotropic", "charge_exchange",
    }

    if not isinstance(data, dict) or set(data) != required:
        raise ValueError("ion data must contain the documented metadata and both tables")
    if not all(isinstance(data[name], str) and data[name].strip()
               for name in ("source", "version")):
        raise ValueError("ion data source and version must be nonempty strings")
    if data["energy_convention"] != "center_of_mass_ev":
        raise ValueError("ion energy convention must be center_of_mass_ev")
    if data["decomposition"] != "isotropic_plus_backscatter":
        raise ValueError("ion data must use the isotropic_plus_backscatter decomposition")

    tables = []
    for name in ("elastic_isotropic", "charge_exchange"):
        table = data[name]
        if not isinstance(table, dict) or set(table) != {"energy_ev", "sigma_m2"}:
            raise ValueError(f"{name} requires energy_ev and sigma_m2 arrays")
        tables.append(CrossSectionTable(table["energy_ev"], table["sigma_m2"]))

    return IonArgonData(*tables, data["source"], data["version"], sha256(raw).hexdigest())


@dataclass(frozen=True)
class IonRateSample:
    """Ion collision rates and cross-section coverage flags."""

    rates_per_s: np.ndarray
    outside_coverage: tuple[str, ...]
    coverage_policy: str = COVERAGE_POLICY

    @property
    def total_per_s(self):
        return float(self.rates_per_s.sum())


@dataclass(frozen=True)
class IonCollision:
    """Ion and neutral post-collision velocities and kinetic energy changes."""

    time_s: float
    position_m: np.ndarray
    parent_id: int
    weight: float
    kind: str
    ion_velocity_m_per_s: np.ndarray
    neutral_velocity_m_per_s: np.ndarray
    neutral_initial_velocity_m_per_s: np.ndarray
    ion_energy_change_ev: float
    neutral_energy_change_ev: float
    fast_neutral_origin: bool
    outside_coverage: tuple[str, ...]
    coverage_policy: str = COVERAGE_POLICY


def _velocity(value, name):
    """Validate a three-component velocity in metres per second."""
    value = np.asarray(value, dtype=float)
    if value.shape != (3,) or not np.isfinite(value).all():
        raise ValueError(f"{name} must contain three finite components")
    return value


def _cross_sections(data, relative_speed):
    """Evaluate both tables at the relative center-of-mass energy in eV."""
    energy = 0.5 * REDUCED_MASS_KG * relative_speed**2 / ELEMENTARY_CHARGE
    channels = (("elastic_isotropic", data.elastic_isotropic),
                ("charge_exchange", data.charge_exchange))
    values = []
    outside = []

    for name, table in channels:
        if energy < table.energy_ev[0] or energy > table.energy_ev[-1]:
            outside.append(name)
        values.append(table.get(energy))

    return np.asarray(values), tuple(outside)


def ion_argon_rates(data, gas_density_per_m3, temperature_k, ion_velocity_m_per_s,
                    quadrature_order=24):
    """Compute n <sigma(g) g> using tensor Gauss–Hermite quadrature.

    The Maxwellian neutral gas has zero bulk drift. Coverage flags describe
    quadrature nodes. Maxwellian tails are unbounded, so these flags do not
    bound coverage error. Converge quadrature order and tabulated energy range.
    """
    ion_velocity = _velocity(ion_velocity_m_per_s, "ion velocity")
    if not np.isfinite(gas_density_per_m3) or gas_density_per_m3 < 0:
        raise ValueError("gas density must be finite and nonnegative")
    if not np.isfinite(temperature_k) or temperature_k < 0:
        raise ValueError("gas temperature must be finite and nonnegative")
    if isinstance(quadrature_order, bool) or not isinstance(quadrature_order, int) or quadrature_order < 2:
        raise ValueError("quadrature_order must be an integer of at least two")

    if temperature_k == 0:
        speed = np.linalg.norm(ion_velocity)
        sections, outside = _cross_sections(data, speed)
        return IonRateSample(gas_density_per_m3 * sections * speed, outside)

    nodes, weights = hermgauss(quadrature_order)
    neutral_scale = np.sqrt(2 * BOLTZMANN_CONSTANT * temperature_k / ARGON_ATOMIC_MASS)
    rates = np.zeros(2)
    outside = set()

    for i, x in enumerate(nodes):
        for j, y in enumerate(nodes):
            for k, z in enumerate(nodes):
                neutral = neutral_scale * np.array([x, y, z])
                speed = np.linalg.norm(ion_velocity - neutral)
                sections, missing = _cross_sections(data, speed)
                rates += weights[i] * weights[j] * weights[k] * sections * speed
                outside.update(missing)

    rates *= gas_density_per_m3 / np.pi**1.5
    return IonRateSample(rates, tuple(sorted(outside)))


def sample_collision_partner(data, temperature_k, ion_velocity_m_per_s, rng,
                             max_attempts=100000):
    """Sample neutral velocity and channel proportional to f(u)*sigma(g)*g.

    The rejection proposal is a mixture of a Maxwellian and a speed-weighted
    Maxwellian. Their mixture has density proportional to f(u)(|v|+|u|).
    The triangle inequality and maximum tabulated cross section provide a
    valid bound, including the unbounded neutral velocity tails.
    """
    ion = _velocity(ion_velocity_m_per_s, "ion velocity")
    if not np.isfinite(temperature_k) or temperature_k < 0:
        raise ValueError("gas temperature must be finite and nonnegative")
    if isinstance(max_attempts, bool) or not isinstance(max_attempts, int) or max_attempts <= 0:
        raise ValueError("max_attempts must be a positive integer")

    maximum_sigma = max(data.elastic_isotropic.sigma_m2) + max(data.charge_exchange.sigma_m2)
    if maximum_sigma <= 0:
        raise ValueError("cross sections have zero collision rate")

    thermal_std = np.sqrt(BOLTZMANN_CONSTANT * temperature_k / ARGON_ATOMIC_MASS)
    ion_speed = np.linalg.norm(ion)
    mean_neutral_speed = np.sqrt(8 / np.pi) * thermal_std
    proposal_scale = ion_speed + mean_neutral_speed
    if proposal_scale == 0:
        raise ValueError("stationary ion and gas have zero collision rate")

    for _ in range(max_attempts):
        if rng.random() < ion_speed / proposal_scale:
            neutral = rng.normal(0, thermal_std, 3)
        else:
            # Speed-weighted Maxwellian has a chi distribution with four degrees.
            neutral_speed = thermal_std * np.linalg.norm(rng.normal(size=4))
            neutral = neutral_speed * _random_direction(rng)

        relative_speed = np.linalg.norm(ion - neutral)
        sections, outside = _cross_sections(data, relative_speed)
        denominator = maximum_sigma * (ion_speed + np.linalg.norm(neutral))
        if denominator > 0 and rng.random() < sections.sum() * relative_speed / denominator:
            channel = int(rng.choice(2, p=sections / sections.sum()))
            return neutral, channel, outside

    raise RuntimeError("collision partner rejection sampler exceeded max_attempts")


def collide_ion(data, temperature_k, velocity_m_per_s, position_m, time_s,
                weight, parent_id, rng):
    """Sample an ion collision and return the ion and outgoing neutral states.

    Isotropic scattering is sampled in the center-of-mass frame. The
    charge-exchange channel reverses the relative velocity, representing the
    backscatter component of the supplied cross-section decomposition.
    """
    velocity = _velocity(velocity_m_per_s, "ion velocity")
    position = np.asarray(position_m, dtype=float)

    if position.shape != (2,) or not np.isfinite(position).all():
        raise ValueError("position must contain two finite coordinates")
    if not np.isfinite(time_s) or time_s < 0 or not np.isfinite(weight) or weight <= 0:
        raise ValueError("time must be nonnegative and weight must be positive")
    if isinstance(parent_id, bool) or not isinstance(parent_id, (int, np.integer)) or parent_id < 0:
        raise ValueError("parent_id must be a nonnegative integer")

    neutral, channel, outside = sample_collision_partner(data, temperature_k, velocity, rng)
    relative = velocity - neutral
    center = (ION_MASS_KG * velocity + ARGON_ATOMIC_MASS * neutral) / (
        ION_MASS_KG + ARGON_ATOMIC_MASS
    )

    if channel == 0:
        outgoing_relative = np.linalg.norm(relative) * _random_direction(rng)
        kind = "elastic_isotropic"
    else:
        outgoing_relative = -relative
        kind = "charge_exchange"

    total_mass = ION_MASS_KG + ARGON_ATOMIC_MASS
    ion_after = center + ARGON_ATOMIC_MASS / total_mass * outgoing_relative
    neutral_after = center - ION_MASS_KG / total_mass * outgoing_relative
    ion_change = 0.5 * ION_MASS_KG * (np.dot(ion_after, ion_after) - np.dot(velocity, velocity)) / ELEMENTARY_CHARGE
    neutral_change = 0.5 * ARGON_ATOMIC_MASS * (np.dot(neutral_after, neutral_after) - np.dot(neutral, neutral)) / ELEMENTARY_CHARGE

    return IonCollision(
        time_s, position.copy(), int(parent_id), float(weight), kind, ion_after,
        neutral_after, neutral, float(ion_change), float(neutral_change),
        channel == 1, outside,
    )
