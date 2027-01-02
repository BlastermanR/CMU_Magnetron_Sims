import unittest
from types import SimpleNamespace

from dolfinx import mesh
from mpi4py import MPI
import numpy as np

from magnetron.collisions.cross_sections import (
    ArgonCollisionData,
    CrossSectionTable,
    ExcitationChannel,
)
from magnetron.constants import ELECTRON_MASS, ELEMENTARY_CHARGE
from magnetron.geometry.domain import GasMesh
from magnetron.particles.population import ParticlePopulation
from magnetron.simulation.pic_step import CollisionModels, advance_particles


def zero_field(x, y, time):
    return (0.0,) * 6


class ParticleStepTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        domain = mesh.create_unit_square(MPI.COMM_SELF, 2, 1)
        count = domain.topology.index_map(2).size_local
        cells = np.arange(count, dtype=np.int32)
        centers = mesh.compute_midpoints(domain, 2, cells)
        tags = mesh.meshtags(domain, 2, cells, np.where(centers[:, 0] < 0.5, 1, 2))
        cls.gas = GasMesh(
            domain, tags,
            {"Air": SimpleNamespace(tag=1, dim=2), "Target": SimpleNamespace(tag=2, dim=2)},
            depth_m=1.0,
        )
        zero = CrossSectionTable([0, 100], [0, 0])
        ionization = CrossSectionTable([15, 100], [1e-18, 1e-18])
        cls.models = CollisionModels(
            1e20, 300, ArgonCollisionData(zero, [ExcitationChannel("off", 0, zero)], ionization, 15),
        )
        cls.speed = np.sqrt(2 * 30 * ELEMENTARY_CHARGE / ELECTRON_MASS)

    def advance(self, x):
        rng = np.random.default_rng(57)
        population = ParticlePopulation()
        population.add(["electron"], [[x, 0.3]], [[self.speed, 0, 0]], [7], [0], [-1], rng)
        population.collision_depths[0] = 0.25
        return advance_particles(
            population, 0, 1e-8, self.gas, zero_field, self.models, {}, rng,
            max_events=20, max_particles=20,
        )

    def test_ionization_midstep_advances_both_births_and_conserves_charge(self):
        step = self.advance(0.1)
        particles = step.population
        birth_time = 0.25 / (self.speed * 1e20 * 1e-18)
        birth_position = [0.1 + self.speed * birth_time, 0.3]
        self.assertEqual(step.collisions, {"electron:ionization": 1})
        self.assertEqual(step.impacts, [])
        np.testing.assert_array_equal(particles.ids, [0, 1, 2])
        np.testing.assert_array_equal(particles.parent_ids, [-1, 0, 0])
        np.testing.assert_allclose(particles.birth_times_s[1:], birth_time, atol=1e-22)
        np.testing.assert_allclose(
            particles.positions_m[1:],
            birth_position + (1e-8 - birth_time) * particles.velocities_m_per_s[1:, :2],
            atol=1e-15,
        )
        self.assertAlmostEqual(
            np.dot(particles.charges_c, particles.weights) / ELEMENTARY_CHARGE, -7
        )

    def test_wall_crossing_before_sampled_collision_books_the_incident_charge_once(self):
        step = self.advance(0.499)
        impact, = step.impacts
        self.assertEqual(impact.boundary.surface_id, "Target")
        self.assertEqual(impact.outcome, "absorbed")
        self.assertEqual(impact.charge_to_surface_c, -7 * ELEMENTARY_CHARGE)
        self.assertEqual(len(step.population), 0)
        self.assertEqual(step.collisions, {})
