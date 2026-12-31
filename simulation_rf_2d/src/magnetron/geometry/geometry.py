from __future__ import annotations

import gmsh

from ..confiparameters.parameters import GeometryParameters


# Fixed extent of the 2D computational air region, in metres.
AIR_DOMAIN_WIDTH_M = 0.08
AIR_DOMAIN_HEIGHT_M = 0.06

# Gmsh uses dimension 2 for plane surfaces and z=0 for this 2D section.
SURFACE_DIMENSION = 2
SECTION_Z_M = 0.0


class MagnetronGeometry:
    """Construct the configured Cartesian cross-section in the Gmsh OCC model.

    The target is centred on x=0 and its lower face lies at y=0. Positive y
    points away from the magnets. All geometry parameters are in metres.
    """
    def __init__(self, parameters: GeometryParameters):
        self.parameters = parameters

    def create(self):
        """Fragment solids and air into conforming regions for mesh tagginparameters.

        Return Gmsh (dimension, entity tag) pairs grouped by material. Air
        consists of the remaining surfaces after the solid fragments are removed.
        The caller must initialize Gmsh and create a model before callinparameters.
        """
        geo = gmsh.model.occ
        entities = self._create_geometry(geo)

        names = list(entities)
        objects = [(SURFACE_DIMENSION, entities[name]) for name in names]

        _, fragments = geo.fragment(objects, [])
        geo.synchronize()

        groups: dict[str, list[tuple[int, int]]] = {
            name: list(fragment_map)
            for name, fragment_map in zip(names, fragments, strict=True)
        }

        solid_names = [name for name in names if name != "air"]
        solid_tags = {
            tag for name in solid_names for dim, tag in groups[name] if dim == SURFACE_DIMENSION
        }

        groups["air"] = [
            (dim, tag) for dim, tag in geo.getEntities(SURFACE_DIMENSION) if tag not in solid_tags
        ]

        return groups

    def _create_geometry(self, geo: gmsh.model.occ):
        """Add the air box, target, backing, magnets and anodes to OCC."""
        parameters = self.parameters

        magnet_bottom_y_m = -parameters.magnet_to_target_distance_m - parameters.magnet_height_m

        return {
            "air": geo.addRectangle(
                -AIR_DOMAIN_WIDTH_M / 2,
                -AIR_DOMAIN_HEIGHT_M / 2,
                SECTION_Z_M,
                AIR_DOMAIN_WIDTH_M,
                AIR_DOMAIN_HEIGHT_M,
            ),
            "target": geo.addRectangle(
                -parameters.target_diameter_m / 2,
                SECTION_Z_M,
                0,
                parameters.target_diameter_m,
                parameters.target_thickness_m,
            ),
            "backing_plate": geo.addRectangle(
                -parameters.target_diameter_m / 2,
                -parameters.magnet_to_target_distance_m,
                SECTION_Z_M,
                parameters.target_diameter_m,
                parameters.magnet_to_target_distance_m,
            ),
            "inner_magnet": geo.addRectangle(
                -parameters.inner_magnet_diameter_m / 2,
                magnet_bottom_y_m,
                SECTION_Z_M,
                parameters.inner_magnet_diameter_m,
                parameters.magnet_height_m,
            ),
            "outer_magnet_left": geo.addRectangle(
                -parameters.outer_magnet_diameter_m / 2 - parameters.outer_magnet_ring_radius_m,
                magnet_bottom_y_m,
                SECTION_Z_M,
                parameters.outer_magnet_diameter_m,
                parameters.magnet_height_m,
            ),
            "outer_magnet_right": geo.addRectangle(
                parameters.outer_magnet_ring_radius_m - parameters.outer_magnet_diameter_m / 2,
                magnet_bottom_y_m,
                SECTION_Z_M,
                parameters.outer_magnet_diameter_m,
                parameters.magnet_height_m,
            ),
            "anode_left": self._add_polygon(
                geo,
                [
                    (
                        -parameters.target_diameter_m / 2 - parameters.anode_cathode_gap_m,
                        magnet_bottom_y_m - parameters.anode_cathode_gap_m,
                    ),
                    (
                        -parameters.target_diameter_m / 2 - parameters.anode_cathode_gap_m - parameters.anode_width_m,
                        magnet_bottom_y_m - parameters.anode_cathode_gap_m,
                    ),
                    (
                        -parameters.target_diameter_m / 2 - parameters.anode_cathode_gap_m - parameters.anode_width_m,
                        parameters.target_thickness_m + parameters.anode_width_m + parameters.anode_cathode_gap_m,
                    ),
                    (
                        -parameters.target_diameter_m / 2 + parameters.anode_width_m,
                        parameters.target_thickness_m + parameters.anode_width_m + parameters.anode_cathode_gap_m,
                    ),
                    (
                        -parameters.target_diameter_m / 2 + parameters.anode_width_m,
                        parameters.target_thickness_m + parameters.anode_cathode_gap_m,
                    ),
                    (
                        -parameters.target_diameter_m / 2 - parameters.anode_cathode_gap_m,
                        parameters.target_thickness_m + parameters.anode_cathode_gap_m,
                    ),
                ],
            ),
            "anode_right": self._add_polygon(
                geo,
                [
                    (
                        parameters.target_diameter_m / 2 + parameters.anode_cathode_gap_m,
                        magnet_bottom_y_m - parameters.anode_cathode_gap_m,
                    ),
                    (
                        parameters.target_diameter_m / 2 + parameters.anode_cathode_gap_m + parameters.anode_width_m,
                        magnet_bottom_y_m - parameters.anode_cathode_gap_m,
                    ),
                    (
                        parameters.target_diameter_m / 2 + parameters.anode_cathode_gap_m + parameters.anode_width_m,
                        parameters.target_thickness_m + parameters.anode_width_m + parameters.anode_cathode_gap_m,
                    ),
                    (
                        parameters.target_diameter_m / 2 - parameters.anode_width_m,
                        parameters.target_thickness_m + parameters.anode_width_m + parameters.anode_cathode_gap_m,
                    ),
                    (
                        parameters.target_diameter_m / 2 - parameters.anode_width_m,
                        parameters.target_thickness_m + parameters.anode_cathode_gap_m,
                    ),
                    (
                        parameters.target_diameter_m / 2 + parameters.anode_cathode_gap_m,
                        parameters.target_thickness_m + parameters.anode_cathode_gap_m,
                    ),
                ],
            ),
        }

    def show(self):
        """Open the Gmsh geometry viewer for this cross-section."""
        gmsh.initialize()
        try:
            gmsh.model.add("magnetron")
            self.create()
            gmsh.fltk.run()
        finally:
            gmsh.finalize()

    def _add_polygon(self, geo, points):
        """Create a closed plane surface from ordered (x, y) vertices in metres."""
        point_tags = [geo.addPoint(x, y, SECTION_Z_M) for x, y in points]

        line_tags = [
            geo.addLine(
                point_tags[i],
                point_tags[(i + 1) % len(point_tags)],
            )
            for i in range(len(point_tags))
        ]

        loop = geo.addCurveLoop(line_tags)
        return geo.addPlaneSurface([loop])
