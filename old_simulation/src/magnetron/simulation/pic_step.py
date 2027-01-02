"""Advance weighted particles through one frozen-electric-field interval."""

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, field

import numpy as np

from ..constants import ELEMENTARY_CHARGE
from ..collisions.electron_argon import (
    advance_optical_depth,
    collide_electron,
    electron_argon_rates,
)
from ..collisions.ion_argon import collide_ion, ion_argon_rates
from ..collisions.surface import SurfaceImpact, resolve_surface_crossing
from ..particles.integrators import advance_boris
from ..particles.population import ParticlePopulation, SPECIES


@dataclass
class StepResult:
    """Trial population and events awaiting acceptance by the runner."""

    population: ParticlePopulation
    impacts: list[SurfaceImpact] = field(default_factory=list)
    fast_neutrals: list[dict] = field(default_factory=list)
    collisions: Counter = field(default_factory=Counter)
    outside_coverage: Counter = field(default_factory=Counter)
    electric_work_j: Counter = field(default_factory=Counter)
    collision_energy_loss_j: float = 0.0
    collision_events: list[dict] = field(default_factory=list)


@dataclass(frozen=True)
class CollisionModels:
    """Neutral-gas conditions and enabled electron and ion collision tables."""

    density_per_m3: float
    temperature_k: float
    electron: object = None
    ion: object = None

    def rate(self, species, velocity, coverage):
        """Return the collision rate in s⁻¹ and count table coverage flags."""
        if species == "electron" and self.electron is not None:
            sample = electron_argon_rates(self.electron, self.density_per_m3, velocity)
        elif species == "argon_ion" and self.ion is not None:
            sample = ion_argon_rates(self.ion, self.density_per_m3, self.temperature_k, velocity)
        else:
            return 0.0

        coverage.update(f"{species}:{name}" for name in sample.outside_coverage)
        return sample.total_per_s


def advance_particles(
    population, start_s, stop_s, gas_mesh, field_at, models, materials, rng,
    *, max_events, max_particles,
):
    """Return a trial step. Commit it together with the clock and RNG."""
    working = deepcopy(population)
    result = StepResult(working)
    removed = []
    index = 0
    events = 0

    def add_births(products, species):
        if not products:
            return
        if len(working) + len(products) - len(removed) > max_particles:
            raise RuntimeError("particle capacity exceeded")

        working.add(
            species,
            [p.position_m for p in products],
            [p.velocity_m_per_s for p in products],
            [p.weight for p in products],
            [p.time_s for p in products],
            [p.parent_id for p in products],
            rng,
        )

    # Appended particles enter this same queue at their physical birth time.
    while index < len(working):
        species = str(working.species[index])
        charge, mass = SPECIES[species]
        particle_id = int(working.ids[index])
        parent_id = int(working.parent_ids[index])
        weight = float(working.weights[index])
        time = max(start_s, float(working.birth_times_s[index]))
        position = working.positions_m[index].copy()
        velocity = working.velocities_m_per_s[index].copy()
        depth = working.collision_depths[index]

        while time < stop_s:
            duration = stop_s - time
            rate_start = models.rate(species, velocity, result.outside_coverage)

            while True:
                midpoint = position + 0.5 * duration * velocity[:2]
                crossing = gas_mesh.first_crossing(position, midpoint)
                if crossing is not None:
                    # A wall reached on the first drift precedes the midpoint kick.
                    flight = 0.5 * duration * crossing.fraction
                    endpoint = np.asarray(crossing.position_m)
                    end_velocity = velocity
                else:
                    endpoint, end_velocity = advance_boris(
                        position, velocity, charge / mass, time, duration, field_at
                    )
                    crossing = gas_mesh.first_crossing(midpoint, endpoint)
                    flight = duration
                    if crossing is not None:
                        flight *= 0.5 * (1.0 + crossing.fraction)
                        endpoint = np.asarray(crossing.position_m)

                rate_end = models.rate(species, end_velocity, result.outside_coverage)
                # Approximate the rate across this candidate flight as linear.
                optical = advance_optical_depth(depth, flight, rate_start, rate_end)
                gas_event = optical.event_fraction is not None and (
                    crossing is None or optical.event_fraction < 1.0
                )
                if gas_event:
                    event_dt = flight * optical.event_fraction
                    if event_dt <= 0.5 * duration:
                        event_position = position + event_dt * velocity[:2]
                    else:
                        event_position = midpoint + (event_dt - 0.5 * duration) * end_velocity[:2]
                    _, event_velocity = advance_boris(
                        position, velocity, charge / mass, time, event_dt, field_at
                    )
                    # Interpolation across a table edge can predict an event at zero rate.
                    if models.rate(species, event_velocity, result.outside_coverage) == 0:
                        duration *= 0.5
                        if time + duration <= time:
                            raise RuntimeError(f"cannot resolve collision cutoff for particle {particle_id}")
                        continue
                break

            # The Boris magnetic rotation does no work. Kinetic change over
            # this collision-free portion measures electric work.
            flight_velocity = event_velocity if gas_event else end_velocity
            result.electric_work_j[species] += (
                0.5 * mass * weight
                * (np.dot(flight_velocity, flight_velocity) - np.dot(velocity, velocity))
            )

            if not gas_event and crossing is None:
                if time + flight <= time:
                    raise RuntimeError(f"particle {particle_id} cannot advance time")
                time = min(stop_s, time + flight)
                position, velocity, depth = endpoint, end_velocity, optical.remaining_depth
                continue

            events += 1
            if events > max_events:
                raise RuntimeError(f"event limit exceeded at {time:.9g} s for particle {particle_id}")

            if gas_event:
                time += event_dt
                position, velocity = event_position, event_velocity
                if species == "electron":
                    event = collide_electron(
                        models.electron, models.density_per_m3, velocity, position,
                        time, weight, particle_id, rng,
                    )
                    velocity = event.electron_velocity_m_per_s
                    add_births(event.products, [p.species for p in event.products])
                else:
                    event = collide_ion(
                        models.ion, models.temperature_k, velocity, position,
                        time, weight, particle_id, rng,
                    )
                    velocity = event.ion_velocity_m_per_s
                    if event.fast_neutral_origin:
                        result.fast_neutrals.append({
                            "parent_id": particle_id, "time_s": time, "weight": weight,
                            "position_m": position.tolist(),
                            "velocity_m_per_s": event.neutral_velocity_m_per_s.tolist(),
                        })
                result.collisions[f"{species}:{event.kind}"] += 1
                result.collision_events.append({
                    "particle_id": particle_id, "species": species,
                    "kind": event.kind, "time_s": time,
                })
                if species == "electron":
                    result.collision_energy_loss_j += (
                        weight * ELEMENTARY_CHARGE
                        * (event.threshold_loss_ev + event.neutral_recoil_energy_ev)
                    )
                else:
                    result.collision_energy_loss_j += (
                        weight * ELEMENTARY_CHARGE * event.neutral_energy_change_ev
                    )
                depth = rng.exponential()
                continue

            time += flight
            # A wall wins a tie with a collision at the same interval endpoint.
            impact = resolve_surface_crossing(
                crossing, time_s=time, particle_id=particle_id, parent_id=parent_id,
                species=species, weight=weight, velocity_m_per_s=end_velocity,
                materials=materials, rng=rng,
            )
            result.impacts.append(impact)
            if impact.outcome == "reflected":
                position = endpoint
                velocity = np.asarray(impact.outgoing[0].velocity_m_per_s)
                depth = optical.remaining_depth
                if depth == 0:
                    # A wall wins an exact tie with a gas collision.
                    depth = rng.exponential()
            else:
                removed.append(index)
                add_births(impact.outgoing, ["electron"] * len(impact.outgoing))
                break

        working.positions_m[index] = position
        working.velocities_m_per_s[index] = velocity
        working.collision_depths[index] = depth
        index += 1

    if removed:
        keep = np.ones(len(working), dtype=bool)
        keep[removed] = False
        working.retain(keep)

    return result
