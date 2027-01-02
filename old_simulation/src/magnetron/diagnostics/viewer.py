"""Visualize saved PIC potential and target ion impacts."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
from dolfinx import fem
from dolfinx.io import gmsh
from mpi4py import MPI


def plot_run(results_dir):
    """Return a figure from the last saved field and target-ion impacts."""
    results = Path(results_dir)
    diagnostics = json.loads((results / "diagnostics.json").read_text())
    samples = diagnostics["samples"]
    if not samples:
        raise ValueError("run contains no recorded field samples")
    imported = gmsh.read_from_msh(str(results / "magnetron.msh"), MPI.COMM_SELF, gdim=2)
    domain = imported.mesh
    space = fem.functionspace(domain, ("Lagrange", 1))
    coordinates = space.tabulate_dof_coordinates()[:, :2]
    count = domain.topology.index_map(2).size_local
    triangles = np.array([space.dofmap.cell_dofs(cell) for cell in range(count)])
    grid = mtri.Triangulation(coordinates[:, 0], coordinates[:, 1], triangles)
    snapshot = samples[-1]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    image = axes[0].tripcolor(grid, snapshot["potential_v"], shading="gouraud")
    figure.colorbar(image, ax=axes[0], label="Potential (V)")
    # P1 potential has a constant gradient within each triangular element.
    coefficients = grid.calculate_plane_coefficients(np.asarray(snapshot["potential_v"]))
    centers = coordinates[triangles].mean(axis=1)
    field = -coefficients[:, :2]
    stride = max(1, len(centers) // 180)
    axes[0].quiver(
        centers[::stride, 0], centers[::stride, 1],
        field[::stride, 0], field[::stride, 1],
        color="black", alpha=0.5, pivot="mid",
    )
    axes[0].set(title=f"Potential at {snapshot['time_s'] * 1e9:.3g} ns", xlabel="x (m)", ylabel="y (m)")
    # Particle IDs are sampled deterministically; missing samples split tracks
    # only when the particle is born or lost between recording times.
    tracks = {}
    for sample in samples:
        for particle in sample["tracks"]:
            tracks.setdefault(particle["id"], []).append(particle["position_m"])
    for positions in tracks.values():
        points = np.asarray(positions)
        axes[0].plot(points[:, 0], points[:, 1], color="white", linewidth=0.8, alpha=0.8)
    axes[0].set_aspect("equal")
    ion_impacts = [
        event for event in diagnostics["impacts"]
        if event["species"] == "argon_ion" and event["boundary"]["surface_id"] == "Target"
    ]
    if ion_impacts:
        energies = [event["energy_ev"] for event in ion_impacts]
        bin_edges = np.histogram_bin_edges(energies, bins="auto")
        axes[1].hist(
            energies, weights=[event["weight"] for event in ion_impacts],
            bins=bin_edges,
        )
    else:
        axes[1].text(0.5, 0.5, "No target ion impacts recorded", ha="center", va="center", transform=axes[1].transAxes)
    axes[1].set(title="Target ion impacts", xlabel="Impact energy (eV)", ylabel="Weighted impacts")
    return figure
