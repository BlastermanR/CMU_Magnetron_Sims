"""Generate and inspect the tagged 2D magnetron mesh."""

from pathlib import Path

import gmsh

from config.parameters import MeshSettings
from .geometry import MagnetronGeometry, SURFACE_DIMENSION


# These physical group tags are part of the mesh file format consumed by the
# field solvers. Keep them stable when changing the geometry or meshing code.
AIR_REGION_TAG = 1
TARGET_REGION_TAG = 2
INNER_MAGNET_REGION_TAG = 10
OUTER_MAGNET_LEFT_REGION_TAG = 11
OUTER_MAGNET_RIGHT_REGION_TAG = 12
BACKING_PLATE_REGION_TAG = 20
ANODE_LEFT_REGION_TAG = 30
ANODE_RIGHT_REGION_TAG = 31

GMSH_MODEL_NAME = "magnetron"


class MagnetronMesh:
    """Create a triangular mesh with a physical group for each material region."""

    # Keys match MagnetronGeometry.create(), while names are stored in Gmsh
    # output and used to find regions in the imported DOLFINx mesh.
    PHYSICAL_GROUPS = {
        "air": (AIR_REGION_TAG, "Air"),
        "target": (TARGET_REGION_TAG, "Target"),
        "inner_magnet": (INNER_MAGNET_REGION_TAG, "InnerMagnet"),
        "outer_magnet_left": (OUTER_MAGNET_LEFT_REGION_TAG, "OuterMagnetLeft"),
        "outer_magnet_right": (OUTER_MAGNET_RIGHT_REGION_TAG, "OuterMagnetRight"),
        "backing_plate": (BACKING_PLATE_REGION_TAG, "BackingPlate"),
        "anode_left": (ANODE_LEFT_REGION_TAG, "AnodeLeft"),
        "anode_right": (ANODE_RIGHT_REGION_TAG, "AnodeRight"),
    }

    def __init__(self, geometry: MagnetronGeometry, settings: MeshSettings):
        self.geometry = geometry
        self.settings = settings

    def generate(self, output_path):
        """Write a 2D Gmsh mesh and return its path.

        Mesh sizes in settings are in metres. Gmsh must be uninitialized when
        called; this method owns its initialization and finalization.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if gmsh.isInitialized():
            raise RuntimeError(
                "Gmsh is already initialized. Finalize it before generating a new mesh."
            )

        gmsh.initialize()
        try:
            gmsh.option.setNumber(
                "Mesh.CharacteristicLengthMin",
                self.settings.min_size_m,
            )
            gmsh.option.setNumber(
                "Mesh.CharacteristicLengthMax",
                self.settings.max_size_m,
            )
            gmsh.model.add(GMSH_MODEL_NAME)
            groups = self.geometry.create()
            self._add_physical_groups(groups)
            gmsh.model.mesh.generate(SURFACE_DIMENSION)
            gmsh.write(str(output_path))
        finally:
            gmsh.finalize()

        return output_path

    def _add_physical_groups(self, groups) -> None:
        """Tag each material's fragmented plane surfaces for mesh export."""
        for region, (physical_tag, physical_name) in self.PHYSICAL_GROUPS.items():
            surface_tags = [
                entity_tag
                for dimension, entity_tag in groups[region]
                if dimension == SURFACE_DIMENSION
            ]
            if not surface_tags:
                raise ValueError(f"No surfaces found for physical group '{physical_name}'.")

            gmsh.model.addPhysicalGroup(SURFACE_DIMENSION, surface_tags, physical_tag)
            gmsh.model.setPhysicalName(SURFACE_DIMENSION, physical_tag, physical_name)


def save_mesh_svg(mesh_path, svg_path, *, particle_box=None):
    """Plot tagged materials, the full mesh, and an optional particle box."""
    from matplotlib.collections import PolyCollection
    from matplotlib.figure import Figure
    from matplotlib.patches import Patch, Rectangle

    # Related physical groups share a color, while retaining their separate
    # tags in the mesh consumed by the simulation.
    materials = (
        ("Target", "#dda85a", (TARGET_REGION_TAG,)),
        ("Magnets", "#9770b5", (INNER_MAGNET_REGION_TAG,
                                  OUTER_MAGNET_LEFT_REGION_TAG,
                                  OUTER_MAGNET_RIGHT_REGION_TAG)),
        ("Backing plate", "#8896a4", (BACKING_PLATE_REGION_TAG,)),
        ("Anodes", "#74b9a2", (ANODE_LEFT_REGION_TAG, ANODE_RIGHT_REGION_TAG)),
    )

    if gmsh.isInitialized():
        raise RuntimeError("Finalize Gmsh before exporting the mesh plot.")

    gmsh.initialize()
    try:
        gmsh.open(str(mesh_path))
        node_tags, coordinates, _ = gmsh.model.mesh.getNodes()
        _, triangle_nodes = gmsh.model.mesh.getElementsByType(2)
        groups = set(gmsh.model.getPhysicalGroups(SURFACE_DIMENSION))
        material_nodes = {}
        for name, _, physical_tags in materials:
            blocks = []
            for physical_tag in physical_tags:
                if (SURFACE_DIMENSION, physical_tag) not in groups:
                    continue
                for entity in gmsh.model.getEntitiesForPhysicalGroup(SURFACE_DIMENSION, physical_tag):
                    _, nodes = gmsh.model.mesh.getElementsByType(2, entity)
                    if nodes.size:
                        blocks.append(nodes.reshape(-1, 3))
            material_nodes[name] = blocks
    finally:
        gmsh.finalize()

    if not triangle_nodes.size:
        raise ValueError(f"No linear triangles found in {mesh_path}")

    node_indices = {tag: index for index, tag in enumerate(node_tags)}
    triangles = [
        [node_indices[tag] for tag in nodes]
        for nodes in triangle_nodes.reshape(-1, 3)
    ]
    points_mm = coordinates.reshape(-1, 3) * 1000
    figure = Figure(figsize=(9, 7), layout="constrained")
    axes = figure.subplots()
    legend = []
    for name, color, _ in materials:
        polygons = [points_mm[[node_indices[tag] for tag in nodes], :2]
                    for block in material_nodes[name] for nodes in block]
        if polygons:
            axes.add_collection(PolyCollection(polygons, facecolors=color,
                                               edgecolors="none", zorder=1))
            legend.append(Patch(facecolor=color, label=name))
    axes.triplot(points_mm[:, 0], points_mm[:, 1], triangles,
                 color="#5084a4", linewidth=0.3, zorder=2)
    if particle_box is not None:
        box_outline = Rectangle(
            (particle_box.x_min_m * 1000, particle_box.y_min_m * 1000),
            (particle_box.x_max_m - particle_box.x_min_m) * 1000,
            (particle_box.y_max_m - particle_box.y_min_m) * 1000,
            fill=False, edgecolor="crimson", linewidth=2, linestyle="--",
            label="Particle simulation box", zorder=5,
        )
        axes.add_patch(box_outline)
        legend.append(box_outline)
    if legend:
        axes.legend(handles=legend, loc="upper left", bbox_to_anchor=(1.01, 1))
    axes.set(xlabel="x (mm)", ylabel="y (mm)", aspect="equal")

    svg_path = Path(svg_path)
    figure.savefig(svg_path, format="svg")
    return svg_path


def mesh_view(mesh_path):
    """Open an existing mesh in Gmsh's interactive viewer.

    Gmsh must be uninitialized; this function owns its initialization and
    finalization.
    """
    mesh_path = Path(mesh_path)
    if not mesh_path.exists():
        raise FileNotFoundError(f"Mesh file not found: {mesh_path}")

    if gmsh.isInitialized():
        raise RuntimeError(
            "Gmsh is already initialized. Finalize it before viewing a mesh."
        )

    gmsh.initialize()
    try:
        gmsh.open(str(mesh_path))
        gmsh.fltk.run()
    finally:
        gmsh.finalize()
