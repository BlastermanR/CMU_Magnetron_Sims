"""Resolve particle crossings at gas-facing surfaces in the PIC solver."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import acos, degrees, floor, hypot, isfinite, sqrt, tau

import numpy as np

from ..constants import ELECTRON_MASS, ELEMENTARY_CHARGE
from ..geometry.domain import BoundaryCrossing, GasBoundary
from ..particles.population import NO_PARENT, SPECIES


@dataclass(frozen=True)
class SurfaceMaterial:
    """Constant wall coefficients for a specified material and incident range.

    Reflection is specular with a fixed retained energy fraction. Secondary
    electrons have fixed energy and a hemisphere distribution per unit solid
    angle proportional to cos(theta)**secondary_cosine_power.
    """

    source: str | None = None
    electron_reflection_probability: float = 0.0
    reflected_energy_fraction: float = 1.0
    ion_secondary_yield: float = 0.0
    secondary_energy_ev: float | None = None
    secondary_cosine_power: float = 1.0

    def __post_init__(self):
        probability = self.electron_reflection_probability
        if not 0 <= probability <= 1:
            raise ValueError("electron reflection probability must be between zero and one")
        if not 0 < self.reflected_energy_fraction <= 1:
            raise ValueError("reflected energy fraction must be positive and at most one")
        if not isfinite(self.ion_secondary_yield) or self.ion_secondary_yield < 0:
            raise ValueError("ion secondary yield must be finite and nonnegative")
        if not isfinite(self.secondary_cosine_power) or self.secondary_cosine_power < 0:
            raise ValueError("secondary cosine power must be finite and nonnegative")

        energy = self.secondary_energy_ev
        if energy is not None and (not isfinite(energy) or energy <= 0):
            raise ValueError("secondary energy must be finite and positive")
        if self.ion_secondary_yield > 0 and energy is None:
            raise ValueError("secondary emission requires an energy in eV")
        if (probability > 0 or self.ion_secondary_yield > 0) and (
            not isinstance(self.source, str) or not self.source.strip()
        ):
            raise ValueError("active material coefficients require a source")


ABSORBING_WALL = SurfaceMaterial()


@dataclass(frozen=True)
class OutgoingElectron:
    """Electron leaving the impact point. A new secondary needs a particle ID."""

    particle_id: int | None
    parent_id: int
    origin: str
    time_s: float
    position_m: tuple[float, float]
    velocity_m_per_s: tuple[float, float, float]
    weight: float


@dataclass(frozen=True)
class SurfaceImpact:
    """Incoming particle and resolved outcome at a single crossing.

    Charge and kinetic energy transfer are weighted macro-particle totals.
    Positive values correspond to gain by the material.
    """

    boundary: GasBoundary
    time_s: float
    position_m: tuple[float, float]
    particle_id: int
    parent_id: int
    species: str
    weight: float
    incoming_velocity_m_per_s: tuple[float, float, float]
    energy_ev: float
    incidence_angle_deg: float
    outcome: str
    outgoing: tuple[OutgoingElectron, ...]
    charge_to_surface_c: float
    kinetic_energy_to_surface_j: float


def _secondary_velocity(normal, material, rng):
    # The planar normal, in-plane tangent and z axis form a local basis.
    cosine = (1.0 - rng.random()) ** (1.0 / (material.secondary_cosine_power + 1))
    azimuth = tau * rng.random()
    tangent = np.array([-normal[1], normal[0], 0.0])
    sine = sqrt(1.0 - cosine**2)
    direction = cosine * normal + sine * np.cos(azimuth) * tangent
    direction[2] = sine * np.sin(azimuth)

    speed = sqrt(2 * material.secondary_energy_ev * ELEMENTARY_CHARGE / ELECTRON_MASS)
    return tuple(float(component) for component in speed * direction)


def resolve_surface_crossing(
    crossing: BoundaryCrossing,
    *,
    time_s: float,
    particle_id: int,
    parent_id: int,
    species: str,
    weight: float,
    velocity_m_per_s,
    materials: Mapping[str, SurfaceMaterial],
    rng: np.random.Generator,
) -> SurfaceImpact:
    """Resolve one crossing selected by GasMesh.first_crossing.

    Configure walls by surface ID. An unconfigured material wall absorbs.
    Outgoing positions equal the impact point. Their gas-directed velocities
    let the mesh crossing query ignore the launch facet when they advance.
    A reflected electron keeps its ID. A secondary records the incident ion
    as its parent and begins at the supplied physical event time.
    """
    if species not in SPECIES:
        raise ValueError(f"unknown particle species {species}")
    if not isfinite(time_s) or time_s < 0 or not isfinite(weight) or weight <= 0:
        raise ValueError("event time must be nonnegative and weight must be positive")
    if particle_id < 0 or parent_id < NO_PARENT:
        raise ValueError("invalid particle or parent ID")

    velocity = np.asarray(velocity_m_per_s, dtype=float)
    if velocity.shape != (3,) or not np.isfinite(velocity).all():
        raise ValueError("incident velocity must have three finite components")
    speed = hypot(*velocity)
    if speed == 0:
        raise ValueError("incident speed must be positive")

    boundary = crossing.boundary
    position = tuple(crossing.position_m)
    normal = np.array([*boundary.normal, 0.0])
    normal_speed = float(np.dot(velocity, normal))
    if normal_speed > 0:
        raise ValueError("incident velocity points into the gas")

    angle = degrees(acos(min(1.0, -normal_speed / speed)))
    charge, mass = SPECIES[species]
    energy_j = 0.5 * mass * speed**2
    outgoing = ()
    charge_to_surface = 0.0
    energy_to_surface = 0.0
    outcome = "exit"

    if boundary.particle_boundary != "exit":
        material = materials.get(boundary.surface_id, ABSORBING_WALL)
        outcome = "absorbed"
        charge_to_surface = charge * weight
        energy_to_surface = energy_j * weight

        if species == "electron":
            # Grazing specular motion has no component back into the gas.
            probability = material.electron_reflection_probability
            if normal_speed < 0 and probability > 0 and rng.random() < probability:
                fraction = material.reflected_energy_fraction
                reflected = sqrt(fraction) * (velocity - 2 * normal_speed * normal)
                outgoing = (
                    OutgoingElectron(
                        particle_id, parent_id, "reflection", time_s, position,
                        tuple(float(component) for component in reflected), weight,
                    ),
                )
                outcome = "reflected"
                charge_to_surface = 0.0
                energy_to_surface -= fraction * energy_j * weight
        elif material.ion_secondary_yield > 0:
            # Stochastic rounding keeps each daughter at the incident weight.
            whole = floor(material.ion_secondary_yield)
            remainder = material.ion_secondary_yield - whole
            emitted = whole + (remainder > 0 and rng.random() < remainder)
            outgoing = tuple(
                OutgoingElectron(
                    None, particle_id, "surface_secondary", time_s, position,
                    _secondary_velocity(normal, material, rng), weight,
                )
                for _ in range(emitted)
            )

            if outgoing:
                outcome = "emitted"
                charge_to_surface += emitted * ELEMENTARY_CHARGE * weight
                energy_to_surface -= (
                    emitted * material.secondary_energy_ev * ELEMENTARY_CHARGE * weight
                )

    return SurfaceImpact(
        boundary=boundary,
        time_s=time_s,
        position_m=position,
        particle_id=particle_id,
        parent_id=parent_id,
        species=species,
        weight=weight,
        incoming_velocity_m_per_s=tuple(float(component) for component in velocity),
        energy_ev=energy_j / ELEMENTARY_CHARGE,
        incidence_angle_deg=angle,
        outcome=outcome,
        outgoing=outgoing,
        charge_to_surface_c=charge_to_surface,
        kinetic_energy_to_surface_j=energy_to_surface,
    )
