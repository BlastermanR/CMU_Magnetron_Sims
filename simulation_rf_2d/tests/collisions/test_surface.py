import unittest
from dataclasses import FrozenInstanceError, replace
from math import sqrt
from types import SimpleNamespace

import numpy as np
from dolfinx import mesh
from mpi4py import MPI

from magnetron.collisions.surface import SurfaceMaterial, resolve_surface_crossing
from magnetron.constants import ELECTRON_MASS, ELEMENTARY_CHARGE
from magnetron.geometry.domain import BoundaryCrossing, GasBoundary, GasMesh


class SurfaceInteractionTests(unittest.TestCase):
    def setUp(self):
        boundary = GasBoundary(
            patch_id=3,
            surface_id="Target",
            adjacent_region="Target",
            electrical_boundary="target_voltage",
            particle_boundary="absorb",
            gas_cell=0,
            vertices=(0, 1),
            area_m2=1.0,
            normal=(-1.0, 0.0),
        )
        self.crossing = BoundaryCrossing(boundary, fraction=0.5, position_m=(0.5, 0.3))
        self.rng = np.random.default_rng(732)

    def resolve(self, species, velocity, materials=None, crossing=None):
        return resolve_surface_crossing(
            crossing or self.crossing,
            time_s=1e-9,
            particle_id=4,
            parent_id=2,
            species=species,
            weight=5.0,
            velocity_m_per_s=velocity,
            materials={} if materials is None else materials,
            rng=self.rng,
        )

    def test_unconfigured_wall_absorbs_and_books_signed_charge_and_kinetic_energy(self):
        for species, expected_charge in (
            ("electron", -5 * ELEMENTARY_CHARGE),
            ("argon_ion", 5 * ELEMENTARY_CHARGE),
        ):
            with self.subTest(species=species):
                impact = self.resolve(species, [1000, 0, 0])
                self.assertEqual(impact.outcome, "absorbed")
                self.assertEqual(impact.outgoing, ())
                self.assertEqual(impact.charge_to_surface_c, expected_charge)
                self.assertAlmostEqual(
                    impact.kinetic_energy_to_surface_j / ELEMENTARY_CHARGE,
                    5 * impact.energy_ev,
                )
                self.assertEqual(impact.incidence_angle_deg, 0)

    def test_grazing_incidence_includes_out_of_plane_velocity(self):
        impact = self.resolve("electron", [0, 0, 1000])
        self.assertEqual(impact.incidence_angle_deg, 90)
        with self.assertRaisesRegex(ValueError, "points into the gas"):
            self.resolve("electron", [-1, 0, 0])

    def test_reflection_preserves_identity_and_accounts_for_lost_kinetic_energy(self):
        material = SurfaceMaterial(
            source="Test reflection coefficients",
            electron_reflection_probability=1.0,
            reflected_energy_fraction=0.25,
        )
        impact = self.resolve("electron", [3000, 0, 4000], {"Target": material})
        self.assertEqual(impact.outcome, "reflected")
        self.assertEqual(impact.charge_to_surface_c, 0)
        outgoing, = impact.outgoing
        self.assertEqual(outgoing.origin, "reflection")
        self.assertEqual(outgoing.particle_id, impact.particle_id)
        self.assertEqual(outgoing.parent_id, impact.parent_id)
        self.assertEqual(outgoing.position_m, impact.position_m)
        self.assertEqual(outgoing.time_s, impact.time_s)
        self.assertEqual(outgoing.weight, impact.weight)
        np.testing.assert_array_equal(outgoing.velocity_m_per_s, [-1500, 0, 2000])
        self.assertAlmostEqual(
            impact.kinetic_energy_to_surface_j / ELEMENTARY_CHARGE,
            0.75 * impact.weight * impact.energy_ev,
        )
        with self.assertRaises(FrozenInstanceError):
            impact.outcome = "changed"

    def test_secondary_has_ion_lineage_gas_direction_and_configured_energy(self):
        material = SurfaceMaterial(
            source="Test emission coefficients",
            ion_secondary_yield=2.0,
            secondary_energy_ev=3.0,
        )
        impact = self.resolve("argon_ion", [2e4, 0, 0], {"Target": material})
        self.assertEqual(impact.outcome, "emitted")
        self.assertEqual(len(impact.outgoing), 2)
        self.assertAlmostEqual(impact.charge_to_surface_c / ELEMENTARY_CHARGE, 15.0)
        self.assertAlmostEqual(
            impact.kinetic_energy_to_surface_j / ELEMENTARY_CHARGE,
            impact.weight * (impact.energy_ev - 2 * material.secondary_energy_ev),
        )
        for electron in impact.outgoing:
            self.assertEqual(electron.origin, "surface_secondary")
            self.assertIsNone(electron.particle_id, "The population assigns a new ID")
            self.assertEqual(electron.parent_id, impact.particle_id)
            self.assertEqual(electron.time_s, impact.time_s)
            self.assertEqual(electron.position_m, impact.position_m)
            self.assertEqual(electron.weight, impact.weight)
            self.assertLess(electron.velocity_m_per_s[0], 0, "Electron leaves toward the gas")
            speed_squared = np.dot(electron.velocity_m_per_s, electron.velocity_m_per_s)
            self.assertAlmostEqual(
                0.5 * ELECTRON_MASS * speed_squared / ELEMENTARY_CHARGE,
                material.secondary_energy_ev,
            )

    def test_fractional_yield_matches_expected_weighted_emission(self):
        material = SurfaceMaterial(
            source="Test fractional yield",
            ion_secondary_yield=1.25,
            secondary_energy_ev=2.0,
        )
        sample_count = 4000
        counts = [
            len(self.resolve("argon_ion", [2e4, 0, 0], {"Target": material}).outgoing)
            for _ in range(sample_count)
        ]
        self.assertEqual(set(counts), {1, 2})
        # For stochastic rounding, only the fractional part contributes variance.
        standard_error = sqrt(0.25 * 0.75 / sample_count)
        self.assertAlmostEqual(np.mean(counts) * 5, 1.25 * 5, delta=4 * standard_error * 5)

    def test_numerical_exit_collects_neither_wall_charge_nor_kinetic_energy(self):
        exit_crossing = replace(
            self.crossing,
            boundary=replace(self.crossing.boundary, particle_boundary="exit"),
        )
        impact = self.resolve("argon_ion", [1000, 0, 0], crossing=exit_crossing)
        self.assertEqual(impact.outcome, "exit")
        self.assertEqual(impact.outgoing, ())
        self.assertEqual(impact.charge_to_surface_c, 0)
        self.assertEqual(impact.kinetic_energy_to_surface_j, 0)
        self.assertGreater(impact.energy_ev, 0, "The incoming energy remains in the exit record")

    def test_active_coefficients_require_provenance_and_emission_energy(self):
        with self.assertRaisesRegex(ValueError, "require a source"):
            SurfaceMaterial(electron_reflection_probability=1.0)
        with self.assertRaisesRegex(ValueError, "requires an energy"):
            SurfaceMaterial(source="Test yield", ion_secondary_yield=1.0)

    def test_emission_starts_at_wall_without_immediate_recontact(self):
        gas = self.make_gas_mesh()
        crossing = gas.first_crossing((0.25, 0.3), (0.75, 0.3))
        self.assertIsNotNone(crossing)
        material = SurfaceMaterial(
            source="Test yield", ion_secondary_yield=1.0, secondary_energy_ev=2.0,
        )
        impact = self.resolve("argon_ion", [1000, 0, 0], {"Target": material}, crossing)
        electron, = impact.outgoing
        np.testing.assert_allclose(electron.position_m, [0.5, 0.3])
        next_position = np.asarray(electron.position_m) + (
            1e-10 * np.asarray(electron.velocity_m_per_s[:2])
        )
        self.assertIsNone(gas.first_crossing(electron.position_m, next_position))
        self.assertIsNotNone(gas.locate_gas_cell(*next_position))

    def test_vertex_crossing_resolves_to_one_impact_and_one_incident_charge(self):
        gas = self.make_gas_mesh()
        start = np.array([0.25, 0.5])
        end = np.array([0.75, -0.5])
        crossing = gas.first_crossing(start, end)
        self.assertIsNotNone(crossing)
        impact = self.resolve("argon_ion", [500, -1000, 0], crossing=crossing)
        np.testing.assert_allclose(impact.position_m, [0.5, 0])
        self.assertEqual(impact.boundary.patch_id, crossing.boundary.patch_id)
        # A tie may select the target or exterior. Only the selected facet counts.
        expected_charge = 0 if crossing.boundary.particle_boundary == "exit" else (
            impact.weight * ELEMENTARY_CHARGE
        )
        self.assertEqual(impact.charge_to_surface_c, expected_charge)

    @staticmethod
    def make_gas_mesh():
        domain = mesh.create_unit_square(MPI.COMM_SELF, 2, 1)
        cells = np.arange(domain.topology.index_map(2).size_local, dtype=np.int32)
        centers = mesh.compute_midpoints(domain, 2, cells)
        cell_tags = mesh.meshtags(domain, 2, cells, np.where(centers[:, 0] < 0.5, 1, 2))
        return GasMesh(
            domain,
            cell_tags,
            {"Air": SimpleNamespace(tag=1, dim=2), "Target": SimpleNamespace(tag=2, dim=2)},
            depth_m=1.0,
        )
