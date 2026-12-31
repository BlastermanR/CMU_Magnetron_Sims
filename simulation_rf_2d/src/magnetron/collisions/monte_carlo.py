from dataclasses import dataclass

import numpy as np

from .kinematics import _energy_ev, _random_direction, _velocity_from_energy
from .cross_sections import ArgonCollisionData


@dataclass
class ParticleBirth:
    time: float
    position: np.ndarray
    velocity: np.ndarray
    species: str


@dataclass
class CollisionEvent:
    time: float
    position: np.ndarray
    energy_before_ev: float
    energy_after_ev: float
    kind: str
    process_name: str = ""


def handle_collision(
    data: ArgonCollisionData,
    rng: np.random.Generator,
    time: float,
    state: np.ndarray,
    collisions: list[CollisionEvent],
    products: list[ParticleBirth],
) -> np.ndarray:
    """Apply one sampled collision to a [x, y, vx, vy, vz] electron state.

    This simplified model keeps elastic electron energy unchanged and treats
    the neutral or ion as stationary; it does not account for recoil.
    Events and births are appended to the supplied lists.
    """
    state = state.copy()
    position = state[:2].copy()
    velocity = state[2:5].copy()

    energy_before = _energy_ev(velocity)

    cross_sections = data.cross_sections(energy_before)
    total = float(np.sum(cross_sections))
    if total <= 0.0:
        return state

    # Select a collision channel in proportion to its cross section.
    probabilities = cross_sections / total
    process_index = int(rng.choice(len(cross_sections), p=probabilities))

    if process_index == 0:
        kind = "elastic"
        process_name = "elastic"
        energy_after = energy_before

    elif process_index <= len(data.excitations):
        kind = "excitation"
        channel = data.excitations[process_index - 1]
        process_name = channel.name
        energy_after = max(0.0, energy_before - channel.threshold_ev)
        products.append(
            ParticleBirth(
                time=time,
                position=position.copy(),
                velocity=np.zeros(3),
                species="Ar*",
            )
        )

    else:
        kind = "ionization"
        process_name = "ionization"
        # Share the energy remaining after ionization equally between electrons.
        available_energy = max(
            0.0,
            energy_before - data.ionization_threshold_ev,
        )
        energy_after = 0.5 * available_energy
        secondary_energy = 0.5 * available_energy

        secondary_velocity = _velocity_from_energy(
            secondary_energy,
            _random_direction(rng),
        )
        products.append(
            ParticleBirth(
                time=time,
                position=position.copy(),
                velocity=secondary_velocity,
                species="electron",
            )
        )
        products.append(
            ParticleBirth(
                time=time,
                position=position.copy(),
                velocity=np.zeros(3),
                species="Ar+",
            )
        )

    # Sample the outgoing primary independently of any secondary electron.
    new_direction = _random_direction(rng)
    state[2:5] = _velocity_from_energy(energy_after, new_direction)

    collisions.append(
        CollisionEvent(
            time=time,
            position=position,
            energy_before_ev=energy_before,
            energy_after_ev=energy_after,
            kind=kind,
            process_name=process_name,
        )
    )

    return state
