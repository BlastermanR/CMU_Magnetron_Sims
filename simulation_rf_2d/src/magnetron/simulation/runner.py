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
from .rf_waveform import RFWaveform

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
    simulated_duration_s: float
    live_electrons: int

def run_particles(config, mesh_path, electric_result, magnetic_result,
                  electric_solver, magnetic_solver, results_dir, *, progress=None):
    """Advance the configured electron source and optionally report progress."""
    if config.field_updates.get("plasma_feedback", False):
        raise NotImplementedError("PIC plasma feedback is not yet implemented")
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
    waveform = RFWaveform(config.electric.frequency_hz, config.electric.rf_voltage_peak_v,
                          config.electric.initial_bias_voltage,
                          config.field_updates["electric"]["enabled"])
    def electric_field(x, y, time):
        values = field_interpolator.evaluate_components(x, y)
        voltage = waveform.voltage(time)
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

    max_live = config.electrons["max_live_electrons"]
    duration = config.simulation["duration_s"]
    method = config.electrons["integration"]["method"]
    max_step = config.electrons["integration"]["max_step_s"]
    max_electrons = config.electrons["max_cascade_electrons"]

    source = config.electrons["source"]
    source_y = geometry_parameters.target_thickness_m + source["target_offset_m"]
    source_half_width = geometry_parameters.target_diameter_m / 2 - source["edge_margin_m"]
    step_delta = config.simulation["step_s"]

    def make_launch(birth_time):
        x = rng.uniform(-source_half_width, source_half_width)
        if not inside_air(x, source_y):
            return None
        energy_ev = rng.uniform(source["energy_min_ev"], source["energy_max_ev"])
        speed = np.sqrt(2.0 * energy_ev * ELEMENTARY_CHARGE / ELECTRON_MASS)
        theta = rng.normal(0.0, np.deg2rad(source["angular_std_deg"]))
        phi = rng.uniform(0.0, 2.0 * np.pi)
        velocity = (
            speed * np.sin(theta) * np.cos(phi),
            speed * np.cos(theta),
            speed * np.sin(theta) * np.sin(phi),
        )
        return birth_time, (x, source_y), velocity

    def refill_launches(start, delta, count):
        for index in range(count):
            birth_time = start + delta * (index + 0.5) / count
            if birth_time >= start + delta:
                break
            launch = make_launch(birth_time)
            if launch is not None:
                yield launch

    fixed_count = config.electrons.get("fixed_primary_count")
    fixed_times = fixed_launches = None
    next_launch = 0
    if fixed_count is not None:
        fixed_times = (np.arange(fixed_count) + 0.5) * (duration / fixed_count)
        fixed_launches = list(map(make_launch, fixed_times))
        if any(launch is None for launch in fixed_launches):
            raise ValueError("A fixed primary launch lies outside the gas domain. Check the source geometry.")

    started = perf_counter()
    electrons = ElectronPopulation(
        sim, (), max_step=max_step, method=method, max_electrons=max_electrons,
        max_live_electrons=max_live,
        rtol=config.electrons["integration"]["rtol"], atol=config.electrons["integration"]["atol"],
    )

    def advance(start, delta):
        nonlocal next_launch
        if fixed_launches is None:
            vacancies = max_live - electrons.live_count
            electrons.step(start, delta, launches=refill_launches(start, delta, vacancies))
            return

        stop = start + delta
        end = int(np.searchsorted(fixed_times, stop, side="left"))
        electrons.advance(
            start, stop, launches=fixed_launches[next_launch:end],
            reserved_primaries=len(fixed_launches) - next_launch,
        )
        next_launch = end

    simulation = SimulationStepper(advance)
    if progress is not None:
        progress(simulation.time, duration, electrons.live_count)
    while simulation.time < duration:
        stop = (simulation.steps + 1) * step_delta
        # Snap the last step to the requested end even if the grid rounds short.
        if stop >= duration - 4 * np.spacing(duration):
            stop = duration
        simulation.step(stop - simulation.time)
        if progress is not None:
            progress(simulation.time, duration, electrons.live_count)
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
        simulated_duration_s=simulation.time,
        live_electrons=electrons.live_count,
    )
