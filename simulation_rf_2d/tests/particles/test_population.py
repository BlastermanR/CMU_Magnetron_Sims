import unittest
from types import SimpleNamespace

import numpy as np
from dolfinx import mesh
from mpi4py import MPI

from magnetron.particles.population import ParticlePopulation, seed_neutral_population
from magnetron.geometry.domain import GasMesh


class PopulationTests(unittest.TestCase):
    def test_neutral_seed_matches_weight_density_and_replays_with_same_seeds(self):
        domain = mesh.create_unit_square(MPI.COMM_SELF, 2, 2)
        cells = np.arange(domain.topology.index_map(2).size_local, dtype=np.int32)
        tags = mesh.meshtags(domain, 2, cells, np.ones(len(cells), dtype=np.int32))
        gas = GasMesh(domain, tags, {"Air": SimpleNamespace(tag=1, dim=2)}, 0.5)
        settings = SimpleNamespace(
            initial_density_per_m3=20.0, macro_particle_weight=1.0,
            electron_temperature_ev=2.0, ion_temperature_ev=0.026,
        )
        def seed():
            return seed_neutral_population(
                gas, settings, np.random.default_rng(4), np.random.default_rng(5)
            )

        population, report = seed()
        replay, replay_report = seed()
        self.assertEqual(report.pairs, 10)
        self.assertEqual(report.realized_density_per_m3, 20.0)
        self.assertEqual(report.pair_rounding_error, 0.0)
        # Equal-weight electron and ion pairs have opposite charge.
        pair_charge = (
            population.charges_c[:report.pairs] * population.weights[:report.pairs]
            + population.charges_c[report.pairs:] * population.weights[report.pairs:]
        )
        np.testing.assert_array_equal(pair_charge, np.zeros(report.pairs))
        np.testing.assert_array_equal(population.positions_m, replay.positions_m)
        np.testing.assert_array_equal(population.velocities_m_per_s, replay.velocities_m_per_s)
        np.testing.assert_array_equal(population.collision_depths, replay.collision_depths)
        self.assertEqual(report, replay_report)
        for x, y in population.positions_m:
            self.assertIsNotNone(gas.locate_gas_cell(x, y), "Every seed belongs to a gas cell")

    def test_compaction_and_growth_preserve_particle_identity_and_collision_depth(self):
        population = ParticlePopulation()
        rng = np.random.default_rng(7)
        ids = population.add(
            ["electron", "argon_ion"], [[0, 0], [1, 1]], [[1, 0, 0], [0, 2, 0]],
            [2, 2], [0, 0], [-1, -1], rng,
        )
        retained_depth = population.collision_depths[1]
        population.retain(np.array([False, True]))
        new_id = population.add(
            ["electron"], [[2, 2]], [[0, 0, 3]], [2], [0.1], [ids[1]], rng,
        )
        np.testing.assert_array_equal(population.ids, [ids[1], new_id[0]])
        np.testing.assert_array_equal(population.parent_ids, [-1, ids[1]])
        self.assertEqual(population.collision_depths[0], retained_depth)
        self.assertGreater(new_id[0], ids[1])

    def test_invalid_particle_batch_does_not_change_population(self):
        population = ParticlePopulation()
        with self.assertRaisesRegex(ValueError, "weight"):
            population.add(["electron"], [[0, 0]], [[0, 0, 0]], [0], [0], [-1],
                           np.random.default_rng(1))
        self.assertEqual(len(population), 0)
        self.assertEqual(population.next_id, 0)


if __name__ == "__main__":
    unittest.main()