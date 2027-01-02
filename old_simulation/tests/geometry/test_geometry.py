import unittest
from dataclasses import replace

import gmsh
import numpy as np

from magnetron.config.loader import load_config
from magnetron.geometry import MagnetronGeometry


class MagnetronGeometryTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config()
        gmsh.initialize()
        self.addCleanup(gmsh.finalize)
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("geometry_test")
        self.groups = MagnetronGeometry(self.config.geometry).create()

    def region_bounds(self, name):
        bounds = np.array([
            gmsh.model.getBoundingBox(dim, tag)
            for dim, tag in self.groups[name]
        ])
        return (
            bounds[:, 0].min(),
            bounds[:, 1].min(),
            bounds[:, 3].max(),
            bounds[:, 4].max(),
        )

    def region_area(self, name):
        return sum(gmsh.model.occ.getMass(dim, tag) for dim, tag in self.groups[name])

    def assert_bounds(self, region, expected):
        # OpenCASCADE bounding boxes include a small geometric tolerance.
        np.testing.assert_allclose(
            self.region_bounds(region), expected, rtol=0, atol=2e-7,
            err_msg=f"Unexpected bounds for {region}",
        )

    def test_air_and_solids_partition_the_full_computational_rectangle(self):
        all_tags = [entity for group in self.groups.values() for entity in group]
        self.assertEqual(len(all_tags), len(set(all_tags)), "Regions must not overlap")
        self.assertEqual(
            set(all_tags), set(gmsh.model.getEntities(2)),
            "Every surface must belong to one material region",
        )
        self.assert_bounds("air", (-0.04, -0.03, 0.04, 0.03))
        self.assertAlmostEqual(
            sum(self.region_area(name) for name in self.groups),
            0.08 * 0.06,
            places=12,
            msg="Fragmented regions must cover the full air box",
        )

    def test_target_and_backing_dimensions_and_placement(self):
        # hardware.yaml defines a 50.8 mm wide target and a 5 mm backing gap.
        self.assert_bounds("target", (-0.0254, 0, 0.0254, 0.003))
        self.assertAlmostEqual(self.region_area("target"), 0.0508 * 0.003)
        self.assert_bounds("backing_plate", (-0.0254, -0.005, 0.0254, 0))
        self.assertAlmostEqual(self.region_area("backing_plate"), 0.0508 * 0.005)

    def test_inner_and_outer_magnets_match_configured_dimensions(self):
        expected = {
            "inner_magnet": (-0.009, -0.015, 0.009, -0.005),
            "outer_magnet_left": (-0.027, -0.015, -0.017, -0.005),
            "outer_magnet_right": (0.017, -0.015, 0.027, -0.005),
        }
        for region, bounds in expected.items():
            with self.subTest(region=region):
                self.assert_bounds(region, bounds)
                self.assertAlmostEqual(
                    self.region_area(region),
                    (bounds[2] - bounds[0]) * (bounds[3] - bounds[1]),
                    msg=f"{region} must occupy its rectangular cross-section",
                )

    def test_anodes_are_mirrored_and_have_the_configured_gap_and_thickness(self):
        self.assert_bounds("anode_left", (-0.0324, -0.018, -0.0214, 0.010))
        self.assert_bounds("anode_right", (0.0214, -0.018, 0.0324, 0.010))
        # Each L shape is a 4 mm wide upright plus a 7 mm wide top extension.
        expected_area = 0.004 * 0.028 + 0.007 * 0.004
        self.assertAlmostEqual(self.region_area("anode_left"), expected_area)
        self.assertAlmostEqual(self.region_area("anode_right"), expected_area)

    def test_target_dimensions_follow_configuration(self):
        gmsh.model.add("alternate_geometry")
        parameters = replace(
            self.config.geometry,
            target_diameter_m=0.048,
            target_thickness_m=0.002,
        )
        self.groups = MagnetronGeometry(parameters).create()
        self.assert_bounds("target", (-0.024, 0, 0.024, 0.002))
        self.assertAlmostEqual(self.region_area("target"), 0.048 * 0.002)


if __name__ == "__main__":
    unittest.main()