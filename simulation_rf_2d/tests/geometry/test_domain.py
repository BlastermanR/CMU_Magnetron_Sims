import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from dolfinx import mesh
from dolfinx.io import gmsh as dolfinx_gmsh
from mpi4py import MPI

from magnetron.config.loader import load_config
from magnetron.geometry import MagnetronGeometry, MagnetronMesh
from magnetron.geometry.domain import GasMesh


class GasMeshTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # The left half of the unit square is gas; the right half is target.
        cls.domain = mesh.create_unit_square(MPI.COMM_SELF, 2, 1)
        centers = mesh.compute_midpoints(cls.domain, 2, np.arange(4, dtype=np.int32))
        region_tags = np.where(centers[:, 0] < 0.5, 1, 2).astype(np.int32)
        cls.tags = mesh.meshtags(cls.domain, 2, np.arange(4, dtype=np.int32), region_tags)
        cls.groups = {
            "Air": SimpleNamespace(tag=1, dim=2),
            "Target": SimpleNamespace(tag=2, dim=2),
        }

    def create_mesh(self, depth=2):
        return GasMesh(self.domain, self.tags, self.groups, depth)

    def test_cell_lookup_distinguishes_gas_from_target(self):
        gas = self.create_mesh()
        self.assertIsNotNone(gas.locate_gas_cell(0.1, 0.3), "Point lies inside the gas")
        self.assertIsNone(gas.locate_gas_cell(0.9, 0.3), "Point lies inside the target")

    def test_cell_volume_and_target_area_use_configured_depth(self):
        gas = self.create_mesh(depth=2)
        # Gas has area 0.5 m² and target interface has length 1 m.
        self.assertAlmostEqual(sum(gas.cell_volumes_m3.values()), 1.0)
        target = [boundary for boundary in gas.boundaries if boundary.surface_id == "Target"]
        self.assertAlmostEqual(sum(boundary.area_m2 for boundary in target), 2.0)

        deeper_gas = self.create_mesh(depth=4)
        self.assertAlmostEqual(sum(deeper_gas.cell_volumes_m3.values()), 2.0)
        self.assertAlmostEqual(
            sum(boundary.area_m2 for boundary in deeper_gas.boundaries),
            2 * sum(boundary.area_m2 for boundary in gas.boundaries),
        )

    def test_target_boundary_normal_and_conditions(self):
        gas = self.create_mesh()
        target = [boundary for boundary in gas.boundaries if boundary.surface_id == "Target"]
        self.assertTrue(target, "The gas-target interface must be present")
        for boundary in target:
            np.testing.assert_allclose(boundary.normal, [-1, 0], atol=1e-12)
            self.assertEqual(boundary.particle_boundary, "absorb")
            self.assertEqual(boundary.electrical_boundary, "target_voltage")

    def test_first_crossing_finds_target_even_when_endpoint_is_inside_solid(self):
        gas = self.create_mesh()
        hit = gas.first_crossing((0.25, 0.3), (0.75, 0.3))
        self.assertIsNotNone(hit)
        self.assertEqual(hit.boundary.surface_id, "Target")
        self.assertAlmostEqual(hit.fraction, 0.5)
        np.testing.assert_allclose(hit.position_m, [0.5, 0.3])

    def test_internal_gas_path_and_tangential_motion_have_no_crossing(self):
        gas = self.create_mesh()
        self.assertIsNone(gas.first_crossing((0.1, 0.3), (0.4, 0.3)))
        self.assertIsNone(gas.first_crossing((0.1, 0), (0.4, 0)))

    def test_surface_birth_ignores_inward_motion_and_detects_outward_motion(self):
        gas = self.create_mesh()
        self.assertIsNone(gas.first_crossing((0.5, 0.3), (0.4, 0.3)))
        outward_hit = gas.first_crossing((0.5, 0.3), (0.6, 0.3))
        self.assertIsNotNone(outward_hit)
        self.assertEqual(outward_hit.fraction, 0)
        self.assertEqual(outward_hit.boundary.surface_id, "Target")

    def test_endpoint_within_crossing_tolerance_is_counted_as_contact(self):
        gas = self.create_mesh()

        # The endpoint is just inside the gas but within the hit tolerance.
        endpoint = (0.5 - 1e-13, 0.3)
        hit = gas.first_crossing((0.25, 0.3), endpoint)

        self.assertIsNotNone(hit)
        self.assertEqual(hit.boundary.surface_id, "Target")
        self.assertEqual(hit.fraction, 1.0, "Contact is clamped to the flight endpoint")
        self.assertEqual(hit.position_m, endpoint)

    def test_outer_edge_is_classified_as_numerical_exit(self):
        gas = self.create_mesh()
        hit = gas.first_crossing((0.1, 0.3), (-1, 0.3))
        self.assertIsNotNone(hit)
        self.assertEqual(hit.boundary.surface_id, "numerical_exit")
        self.assertEqual(hit.boundary.particle_boundary, "exit")

    def test_vertex_crossing_selects_lowest_facet_id(self):
        gas = self.create_mesh()
        hit = gas.first_crossing((0.25, 0.5), (0.75, -0.5))
        self.assertIsNotNone(hit)
        np.testing.assert_allclose(hit.position_m, [0.5, 0])
        vertex_facets = [
            boundary.patch_id
            for boundary in gas.boundaries
            if any(np.allclose(gas._positions[vertex], [0.5, 0])
                   for vertex in boundary.vertices)
        ]
        self.assertEqual(hit.boundary.patch_id, min(vertex_facets))

    def test_generated_magnetron_mesh_exposes_target_anodes_and_exit(self):
        config = load_config()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mesh.msh"
            MagnetronMesh(MagnetronGeometry(config.geometry), config.mesh).generate(path)
            imported = dolfinx_gmsh.read_from_msh(str(path), MPI.COMM_SELF, gdim=2)
            gas = GasMesh(imported.mesh, imported.cell_tags, imported.physical_groups, 0.01)
            surfaces = {boundary.surface_id for boundary in gas.boundaries}
            self.assertTrue(
                {"Target", "AnodeLeft", "AnodeRight", "numerical_exit"} <= surfaces,
                "Each configured gas-facing surface must be identified",
            )
            self.assertGreater(sum(gas.cell_volumes_m3.values()), 0, "Gas volume must be positive")

    def test_depth_must_be_positive_finite_and_numeric(self):
        for depth in (0, -1, float("nan"), True):
            with self.subTest(depth=depth), self.assertRaises(ValueError):
                self.create_mesh(depth)


if __name__ == "__main__":
    unittest.main()