from dataclasses import dataclass
from math import isfinite

import matplotlib.tri as mtri
import numpy as np


# Absolute tolerance for coordinates assigned to the same vertex, in metres.
VERTEX_COORDINATE_TOLERANCE_M = 1e-14
# Relative tolerance for near-parallel motion, endpoints and coincident hits.
CROSSING_RELATIVE_TOLERANCE = 1e-12


def make_air_domain_checker(domain, cell_tags, air_tag):
    """Return a cached point-in-air predicate for the reference particle solver."""
    tdim = domain.topology.dim
    if tdim != 2:
        raise ValueError("Air domain checker requires a 2D mesh.")

    domain.topology.create_connectivity(tdim, 0)

    points = domain.geometry.x[:, :2]
    connectivity = domain.topology.connectivity(tdim, 0)
    num_cells = domain.topology.index_map(tdim).size_local

    air_cells = cell_tags.find(air_tag)
    air_cells = air_cells[air_cells < num_cells]

    triangles = []
    for cell in air_cells:
        vertices = connectivity.links(int(cell))
        if len(vertices) != 3:
            raise ValueError("Expected triangular cells. Check the mesh cell type.")
        triangles.append(vertices)

    if not triangles:
        raise ValueError("No local Air cells found. Check the Air physical group tag.")

    triangulation = mtri.Triangulation(
        points[:, 0],
        points[:, 1],
        np.asarray(triangles, dtype=np.int32),
    )
    finder = triangulation.get_trifinder()
    last_point = None
    last_result = False

    def inside_air(x: float, y: float) -> bool:
        nonlocal last_point, last_result
        point = (x, y)
        if point != last_point:
            last_result = finder(float(x), float(y)) >= 0
            last_point = point
        return last_result

    return inside_air


@dataclass(frozen=True)
class GasBoundary:
    """A gas-facing facet with a normal pointing into the gas.

    patch_id is the facet index in the imported mesh. surface_id identifies
    the adjacent physical region or the numerical exit. area_m2 includes the
    configured out-of-plane depth.
    """

    patch_id: int
    surface_id: str
    adjacent_region: str | None
    electrical_boundary: str
    particle_boundary: str
    gas_cell: int
    vertices: tuple[int, int]
    area_m2: float
    normal: tuple[float, float]


@dataclass(frozen=True)
class BoundaryCrossing:
    """First outward intersection, with segment fraction and position in metres."""

    boundary: GasBoundary
    fraction: float
    position_m: tuple[float, float]


class GasMesh:
    """Serial adapter for a linear triangular DOLFINx mesh.

    Patch IDs are facet indices, stable for the same imported mesh.
    Surface IDs are physical region names or numerical_exit. Coordinates
    and depth are in metres. Volumes and boundary areas include depth.
    Cell and facet IDs refer to the supplied mesh, which must be shared with
    the field solver. Every local cell requires a physical region tag.
    """

    def __init__(self, domain, cell_tags, physical_groups, depth_m):
        if isinstance(depth_m, bool) or not isfinite(depth_m) or depth_m <= 0:
            raise ValueError("depth_m must be finite and positive")
        if domain.comm.size != 1:
            raise ValueError("GasMesh currently supports one MPI rank")
        if domain.topology.dim != 2:
            raise ValueError("GasMesh requires a two-dimensional mesh")
        # DOLFINx entity dimensions are 0 for vertices, 1 for facets, 2 for cells.
        self.domain = domain
        self.depth_m = float(depth_m)
        topology = domain.topology
        for source, target in ((2, 0), (1, 0), (1, 2)):
            topology.create_connectivity(source, target)
        cell_vertices = topology.connectivity(2, 0)
        facet_vertices = topology.connectivity(1, 0)
        facet_cells = topology.connectivity(1, 2)
        num_cells = topology.index_map(2).size_local
        num_facets = topology.index_map(1).size_local
        if domain.geometry.cmaps[0].degree != 1:
            raise ValueError("GasMesh requires linear triangular geometry")
        cell_geometry = domain.geometry.dofmaps[0]
        points = np.asarray(domain.geometry.x[:, :2])
        vertex_positions = {}
        triangles = {}
        for cell in range(num_cells):
            vertices = cell_vertices.links(cell)
            dofs = cell_geometry[cell]
            if len(vertices) != 3 or len(dofs) != 3:
                raise ValueError("GasMesh requires linear triangular cells")
            for vertex, dof in zip(vertices, dofs):
                position = points[int(dof)]
                old = vertex_positions.setdefault(int(vertex), position.copy())
                if not np.allclose(
                    old, position, rtol=0, atol=VERTEX_COORDINATE_TOLERANCE_M
                ):
                    raise ValueError("Inconsistent mesh vertex coordinates")
            triangles[cell] = tuple(int(v) for v in vertices)

        region_by_tag = {
            group.tag: name
            for name, group in physical_groups.items()
            if group.dim == 2
        }
        if "Air" not in physical_groups:
            raise ValueError("Air physical group is missing")
        region_by_cell = {}
        for cell, tag in zip(cell_tags.indices, cell_tags.values):
            if int(cell) < num_cells:
                if int(tag) not in region_by_tag:
                    raise ValueError(f"Unknown cell region tag {tag}")
                region_by_cell[int(cell)] = region_by_tag[int(tag)]
        if len(region_by_cell) != num_cells:
            raise ValueError("Every mesh cell must have a physical region")
        self.gas_cells = np.array(
            [cell for cell in range(num_cells) if region_by_cell[cell] == "Air"],
            dtype=np.int32,
        )
        if not len(self.gas_cells):
            raise ValueError("No Air cells found")

        vertex_ids = sorted(vertex_positions)
        index = {vertex: i for i, vertex in enumerate(vertex_ids)}
        coordinates = np.array([vertex_positions[v] for v in vertex_ids])
        gas_triangles = np.array(
            [[index[v] for v in triangles[int(cell)]] for cell in self.gas_cells],
            dtype=np.int32,
        )
        triangulation = mtri.Triangulation(
            coordinates[:, 0], coordinates[:, 1], gas_triangles
        )
        self._finder = triangulation.get_trifinder()
        self.cell_volumes_m3 = {}
        for cell in self.gas_cells:
            a, b, c = (vertex_positions[v] for v in triangles[int(cell)])
            # The determinant gives twice the signed area of the triangle.
            edge_ab = b - a
            edge_ac = c - a
            area = abs(edge_ab[0] * edge_ac[1] - edge_ab[1] * edge_ac[0]) / 2
            if area <= 0:
                raise ValueError(f"Degenerate gas cell {cell}")
            self.cell_volumes_m3[int(cell)] = float(area * depth_m)

        boundaries = []
        for facet in range(num_facets):
            cells = [int(c) for c in facet_cells.links(facet)]
            gas = [c for c in cells if region_by_cell[c] == "Air"]
            if len(gas) != 1:
                continue
            if len(cells) not in (1, 2):
                raise ValueError(f"Invalid gas facet {facet}")
            solid = next((region_by_cell[c] for c in cells if c != gas[0]), None)
            vertices = tuple(int(v) for v in facet_vertices.links(facet))
            if len(vertices) != 2:
                raise ValueError("Expected line facets")
            a, b = (vertex_positions[v] for v in vertices)
            tangent = b - a
            length = np.linalg.norm(tangent)
            if length <= 0:
                raise ValueError(f"Degenerate facet {facet}")
            # Orient the perpendicular toward the gas cell centroid.
            normal = np.array([-tangent[1], tangent[0]]) / length
            centroid = np.mean(
                [vertex_positions[v] for v in triangles[gas[0]]], axis=0
            )
            if np.dot(normal, centroid - (a + b) / 2) < 0:
                normal = -normal
            if solid is None:
                surface_id, electrical, particle = "numerical_exit", "natural", "exit"
            elif solid == "Target":
                surface_id, electrical, particle = solid, "target_voltage", "absorb"
            elif solid in ("AnodeLeft", "AnodeRight"):
                surface_id, electrical, particle = solid, "ground", "absorb"
            else:
                # Match the reference field solver at non-electrode materials.
                surface_id, electrical, particle = solid, "material_interface", "absorb"
            boundaries.append(
                GasBoundary(
                    patch_id=facet,
                    surface_id=surface_id,
                    adjacent_region=solid,
                    electrical_boundary=electrical,
                    particle_boundary=particle,
                    gas_cell=gas[0],
                    vertices=vertices,
                    area_m2=float(length * depth_m),
                    normal=tuple(normal),
                )
            )
        self.boundaries = tuple(boundaries)
        self._positions = vertex_positions

    def locate_gas_cell(self, x, y):
        """Return the original mesh cell index or None outside the gas."""
        index = int(self._finder(float(x), float(y)))
        return None if index < 0 else int(self.gas_cells[index])

    def first_crossing(self, start, end):
        """Return the first outward crossing, including an outward start on a wall.

        Positions are two-dimensional coordinates in metres. The segment must
        start in the gas or on a gas-facing boundary. Motion into the gas or
        parallel to the boundary does not produce an immediate crossing.
        Equal-time vertex hits resolve by the lowest facet ID.
        """
        start = np.asarray(start, dtype=float)
        end = np.asarray(end, dtype=float)
        if start.shape != (2,) or end.shape != (2,) or not (
            np.all(np.isfinite(start)) and np.all(np.isfinite(end))
        ):
            raise ValueError("start and end must be finite 2D positions")
        motion = end - start
        scale = np.linalg.norm(motion)
        if scale == 0:
            return None
        candidates = []
        for boundary in self.boundaries:
            a, b = (self._positions[v] for v in boundary.vertices)
            normal = np.asarray(boundary.normal)
            # A negative normal component moves out of the gas.
            normal_motion = float(np.dot(motion, normal))
            tolerance = CROSSING_RELATIVE_TOLERANCE * max(
                scale, np.linalg.norm(b - a)
            )
            if normal_motion >= -tolerance:
                continue
            distance = float(np.dot(start - a, normal))
            fraction = -distance / normal_motion
            if not (
                -CROSSING_RELATIVE_TOLERANCE
                <= fraction
                <= 1 + CROSSING_RELATIVE_TOLERANCE
            ):
                continue
            fraction = float(np.clip(fraction, 0, 1))
            position = start + fraction * motion
            edge = b - a
            # Check that the line intersection lies on this finite facet.
            along = float(np.dot(position - a, edge) / np.dot(edge, edge))
            if (
                -CROSSING_RELATIVE_TOLERANCE
                <= along
                <= 1 + CROSSING_RELATIVE_TOLERANCE
            ):
                candidates.append((fraction, boundary.patch_id, boundary, position))
        if not candidates:
            return None
        first = min(item[0] for item in candidates)
        tied = [
            item for item in candidates
            if abs(item[0] - first) <= CROSSING_RELATIVE_TOLERANCE
        ]
        fraction, _, boundary, position = min(tied, key=lambda item: item[1])
        return BoundaryCrossing(boundary, fraction, tuple(position))