import tempfile
import unittest
from pathlib import Path

from dolfinx.io import gmsh as dolfinx_gmsh
from mpi4py import MPI

from magnetron.config.loader import load_config
from magnetron.geometry import MagnetronGeometry, MagnetronMesh


class PhysicalMeshGroupTests(unittest.TestCase):
    def test_generated_mesh_preserves_all_region_names_and_tags(self):
        config = load_config()
        expected_tags = {
            "Air": 1,
            "Target": 2,
            "InnerMagnet": 10,
            "OuterMagnetLeft": 11,
            "OuterMagnetRight": 12,
            "BackingPlate": 20,
            "AnodeLeft": 30,
            "AnodeRight": 31,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "magnetron.msh"
            MagnetronMesh(MagnetronGeometry(config.geometry), config.mesh).generate(path)
            imported = dolfinx_gmsh.read_from_msh(str(path), MPI.COMM_SELF, gdim=2)
            actual_tags = {
                name: group.tag for name, group in imported.physical_groups.items()
            }
            self.assertEqual(actual_tags, expected_tags)
            for region, tag in expected_tags.items():
                with self.subTest(region=region):
                    self.assertGreater(
                        len(imported.cell_tags.find(tag)), 0,
                        f"{region} must contain mesh cells",
                    )


if __name__ == "__main__":
    unittest.main()