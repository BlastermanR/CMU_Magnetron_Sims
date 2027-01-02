"""Weighted electron and argon-ion state for the PIC solver."""

from dataclasses import dataclass

import numpy as np

from ..constants import ARGON_ATOMIC_MASS, ELECTRON_MASS, ELEMENTARY_CHARGE


# Singly ionized argon has lost one electron.
SPECIES = {
    "electron": (-ELEMENTARY_CHARGE, ELECTRON_MASS),
    "argon_ion": (ELEMENTARY_CHARGE, ARGON_ATOMIC_MASS - ELECTRON_MASS),
}
NO_PARENT = -1


@dataclass(frozen=True)
class SeedReport:
    """Requested and realized physical density after macro-particle rounding."""

    requested_density_per_m3: float
    realized_density_per_m3: float
    pairs: int
    pair_rounding_error: float
    volume_m3: float


class ParticlePopulation:
    """Particle arrays with velocities and positions at the same physical time.

    IDs are never reused after removal. Optical depth is the remaining
    dimensionless collision depth; new particles receive a fresh exponential
    draw from the supplied collision RNG.
    """

    def __init__(self):
        self.ids = np.empty(0, dtype=np.int64)
        self.parent_ids = np.empty(0, dtype=np.int64)
        self.species = np.empty(0, dtype="U9")
        self.positions_m = np.empty((0, 2))
        self.velocities_m_per_s = np.empty((0, 3))
        self.weights = np.empty(0)
        self.birth_times_s = np.empty(0)
        self.collision_depths = np.empty(0)
        self.next_id = 0

    def __len__(self):
        return len(self.ids)

    @property
    def charges_c(self):
        """Return the charge of each represented particle in coulombs."""
        return np.array([SPECIES[name][0] for name in self.species])

    @property
    def masses_kg(self):
        """Return the mass of each represented particle in kilograms."""
        return np.array([SPECIES[name][1] for name in self.species])

    def add(self, species, positions_m, velocities_m_per_s, weights,
            birth_times_s, parent_ids, collision_rng):
        """Append a batch atomically and return its assigned IDs."""
        positions = np.asarray(positions_m, dtype=float)
        velocities = np.asarray(velocities_m_per_s, dtype=float)
        names = np.asarray(species)

        if names.ndim != 1:
            raise ValueError("species must be a one-dimensional array")
        count = len(names)
        weights = np.asarray(weights, dtype=float)
        times = np.asarray(birth_times_s, dtype=float)
        parents = np.asarray(parent_ids)

        if positions.shape != (count, 2) or velocities.shape != (count, 3):
            raise ValueError("positions and velocities must have shapes (N, 2) and (N, 3)")
        if weights.shape != (count,) or times.shape != (count,) or parents.shape != (count,):
            raise ValueError("weights, birth times and parent IDs must have shape (N,)")
        if not np.issubdtype(parents.dtype, np.integer):
            raise ValueError("parent IDs must be integers")
        if any(name not in SPECIES for name in names):
            raise ValueError("unknown particle species")
        if not all(np.isfinite(array).all() for array in (positions, velocities, weights, times)):
            raise ValueError("particle state must be finite")
        if np.any(weights <= 0) or np.any(times < 0) or np.any(parents < NO_PARENT):
            raise ValueError("invalid particle weight, birth time or parent ID")
        if self.next_id + count > np.iinfo(np.int64).max:
            raise OverflowError("particle IDs exhausted")

        new_ids = np.arange(self.next_id, self.next_id + count, dtype=np.int64)
        depths = collision_rng.exponential(size=count)
        # Prepare every array before changing the population.
        updated = {
            "ids": np.concatenate((self.ids, new_ids)),
            "parent_ids": np.concatenate((self.parent_ids, parents.astype(np.int64))),
            "species": np.concatenate((self.species, names.astype("U9"))),
            "positions_m": np.concatenate((self.positions_m, positions)),
            "velocities_m_per_s": np.concatenate((self.velocities_m_per_s, velocities)),
            "weights": np.concatenate((self.weights, weights)),
            "birth_times_s": np.concatenate((self.birth_times_s, times)),
            "collision_depths": np.concatenate((self.collision_depths, depths)),
        }
        for name, values in updated.items():
            setattr(self, name, values)

        self.next_id += count
        return new_ids

    def retain(self, mask):
        """Remove particles selected by a false entry without changing their IDs."""
        mask = np.asarray(mask)
        if mask.dtype != np.bool_ or mask.shape != (len(self),):
            raise ValueError("mask must contain one boolean per particle")

        names = ("ids", "parent_ids", "species", "positions_m", "velocities_m_per_s",
                 "weights", "birth_times_s", "collision_depths")
        updated = {name: getattr(self, name)[mask] for name in names}
        for name, values in updated.items():
            setattr(self, name, values)


def seed_neutral_population(gas_mesh, settings, launch_rng, collision_rng, *, max_pairs=None):
    """Seed uniformly distributed equal-weight pairs in the gas triangles.

    Round the total pair count to the nearest integer. Position samples use
    area-weighted triangle selection and uniform barycentric coordinates.
    Velocities are independent zero-drift Maxwellians with kT in eV.
    """
    volumes = np.array([gas_mesh.cell_volumes_m3[int(cell)] for cell in gas_mesh.gas_cells])
    volume = float(volumes.sum())
    expected_pairs = settings.initial_density_per_m3 * volume / settings.macro_particle_weight

    if not np.isfinite(expected_pairs) or expected_pairs > np.iinfo(np.int64).max // 2:
        raise ValueError("requested particle count is too large")

    pairs = int(np.floor(expected_pairs + 0.5))
    if max_pairs is not None and pairs > max_pairs:
        raise ValueError(f"seed needs {pairs} pairs, exceeding the limit of {max_pairs}")
    if pairs == 0:
        raise ValueError("seed parameters produce zero particle pairs")

    selected = launch_rng.choice(len(volumes), size=pairs, p=volumes / volume)
    mesh = gas_mesh.domain
    cell_dofs = mesh.geometry.dofmaps[0]
    points = mesh.geometry.x[:, :2]
    triangles = np.array([points[cell_dofs[int(gas_mesh.gas_cells[i])]] for i in selected])

    random = launch_rng.random((pairs, 2))
    root = np.sqrt(random[:, 0])
    barycentric = np.column_stack((1 - root, root * (1 - random[:, 1]), root * random[:, 1]))
    positions = np.einsum("ni,nij->nj", barycentric, triangles)

    electron_std = np.sqrt(settings.electron_temperature_ev * ELEMENTARY_CHARGE / SPECIES["electron"][1])
    ion_std = np.sqrt(settings.ion_temperature_ev * ELEMENTARY_CHARGE / SPECIES["argon_ion"][1])
    velocities = np.concatenate((
        launch_rng.normal(0, electron_std, (pairs, 3)),
        launch_rng.normal(0, ion_std, (pairs, 3)),
    ))

    population = ParticlePopulation()
    population.add(
        np.array(["electron"] * pairs + ["argon_ion"] * pairs),
        np.concatenate((positions, positions)), velocities,
        np.full(2 * pairs, settings.macro_particle_weight),
        np.zeros(2 * pairs), np.full(2 * pairs, NO_PARENT, dtype=np.int64),
        collision_rng,
    )

    report = SeedReport(
        settings.initial_density_per_m3,
        pairs * settings.macro_particle_weight / volume,
        pairs,
        pairs - expected_pairs,
        volume,
    )

    return population, report