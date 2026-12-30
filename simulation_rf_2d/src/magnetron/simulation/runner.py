"""Particle setup and shared simulation loop."""
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
import numpy as np
from mpi4py import MPI
from dolfinx.io import gmsh as dolfinx_gmsh
from ..collisions import ArgonGas, make_argon_collision_data
from ..constants import ELEMENTARY_CHARGE, ELECTRON_MASS
from ..fields import FieldInterpolator2D
from ..geometry import make_air_domain_checker
from ..particles import ElectronPopulation, ElectronTrajectory
from .time_integration import SimulationStepper

@dataclass
class RunResult:
    cascades: list
    trajectories: list
    ionizations: list
    truncated_cascades: int
    elapsed_s: float
    collision_data: object
    electric_field: object
    magnetic_field: object

def run_particles(config, mesh_path, electric_result, magnetic_result,
                  electric_solver, magnetic_solver, results_dir):
    """Advance electrons and refresh selected fields at shared step boundaries."""
    geometry_parameters = config.geometry
    results_dir = Path(results_dir)
    current = {"electric": electric_result, "magnetic": magnetic_result}
    def rebuild_interpolator():
        return FieldInterpolator2D(
            current["electric"].domain,
            {"Ex": current["electric"].ex, "Ey": current["electric"].ey,
             "Bx": current["magnetic"].bx, "By": current["magnetic"].by},
        )
    field_interpolator = rebuild_interpolator()
    # One periodic table and one unit-voltage spatial map describe the drive.
    phase_samples = np.sin(2.0 * np.pi * np.arange(4096) / 4096)
    def electric_field(x, y, time):
        values = field_interpolator.evaluate_components(x, y)
        phase = (time * config.electric.frequency_hz % 1.0) * len(phase_samples)
        index = int(phase)
        fraction = phase - index
        sine = (1.0 - fraction) * phase_samples[index] + fraction * phase_samples[(index + 1) % len(phase_samples)]
        voltage = config.electric.initial_bias_voltage
        if config.field_updates["electric"]["enabled"]:
            voltage += config.electric.rf_voltage_peak_v * sine
        return voltage * values[0], voltage * values[1], 0.0
    def magnetic_field(x, y):
        values = field_interpolator.evaluate_components(x, y)
        return values[2], values[3], 0.0

    mesh_data = dolfinx_gmsh.read_from_msh(
        str(mesh_path),
        MPI.COMM_WORLD,
        gdim=2,
    )

    air_tag = mesh_data.physical_groups["Air"].tag

    inside_air = make_air_domain_checker(
        mesh_data.mesh,
        mesh_data.cell_tags,
        air_tag,
    )

    argon = ArgonGas(
        pressure_pa=config.gas["pressure_pa"],
        temperature_k=config.gas["temperature_k"],
    )

    collision_data = make_argon_collision_data()

    sim = ElectronTrajectory(
        electric_field=electric_field,
        magnetic_field=magnetic_field,
        inside_domain=inside_air,
        gas=argon,
        collision_data=collision_data,
        seed=config.simulation["collision_seed"],
        time_dependent_electric=True,
    )

    print(f"Argon number density: {argon.number_density():.3e} m⁻³")

    rng = np.random.default_rng(config.simulation["launch_seed"])

    N = config.electrons["initial_count"]
    duration = config.simulation["duration_s"]
    method = config.electrons["integration"]["method"]
    max_step = config.electrons["integration"]["max_step_s"]
    max_electrons = config.electrons["max_cascade_electrons"]

    source_y = geometry_parameters.target_thickness_m + config.electrons["source"]["target_offset_m"]

    x_candidates = np.linspace(
        -geometry_parameters.target_diameter_m / 2 + config.electrons["source"]["edge_margin_m"],
        geometry_parameters.target_diameter_m / 2 - config.electrons["source"]["edge_margin_m"],
        N,
    )

    # The shared step controls when components exchange state.
    step_delta = config.simulation["step_s"]
    launches = []
    for x_start in x_candidates:
        x0 = float(x_start)
        y0 = float(source_y)

        if not inside_air(x0, y0):
            print(f"Skipped starting point x={x0 * 1e3:.2f} mm")
            continue

        energy_ev = rng.uniform(config.electrons["source"]["energy_min_ev"], config.electrons["source"]["energy_max_ev"])
        speed = np.sqrt(2.0 * energy_ev * ELEMENTARY_CHARGE / ELECTRON_MASS)
        theta = rng.normal(0.0, np.deg2rad(config.electrons["source"]["angular_std_deg"]))
        phi = rng.uniform(0.0, 2.0 * np.pi)
        initial_velocity = (
            speed * np.sin(theta) * np.cos(phi),
            speed * np.cos(theta),
            speed * np.sin(theta) * np.sin(phi),
        )

        launches.append(((x0, y0), initial_velocity))


    started = perf_counter()
    electrons = ElectronPopulation(
        sim, launches, max_step=max_step, method=method, max_electrons=max_electrons,
        rtol=config.electrons["integration"]["rtol"], atol=config.electrons["integration"]["atol"],
    )
    def advance(start, delta):
        electrons.step(start, delta)
    simulation = SimulationStepper(advance)
    while simulation.time < duration:
        simulation.step(min(step_delta, duration - simulation.time))
    cascades = electrons.results()
    return RunResult(
        cascades=cascades,
        trajectories=[track for cascade in cascades for track in cascade.trajectories],
        ionizations=[event for cascade in cascades for event in cascade.ionizations],
        truncated_cascades=sum(cascade.truncated for cascade in cascades),
        elapsed_s=perf_counter() - started,
        collision_data=collision_data,
        electric_field=current["electric"],
        magnetic_field=current["magnetic"],
    )
