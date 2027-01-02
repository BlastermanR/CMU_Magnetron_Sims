"""Run the serial prescribed-voltage PIC–MCC simulation."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from dolfinx.io import gmsh
from mpi4py import MPI

from ..constants import ELEMENTARY_CHARGE
from ..collisions.electron_argon import bundled_argon_provenance
from ..collisions.gas import ArgonGas
from ..collisions.ion_argon import COVERAGE_POLICY, load_ion_argon_data
from ..collisions.lxcat import make_argon_collision_data
from ..config.loader import load_config
from ..diagnostics.analysis import impact_flux, rf_phase, sheath_edge_from_profile, velocity_moments
from ..fields.magnetostatic import MagnetostaticSimulation
from ..fields.pic_electrostatic import PICElectrostaticSolver
from ..geometry.domain import GasMesh
from ..geometry.geometry import MagnetronGeometry
from ..geometry.mesh import MagnetronMesh
from ..particles.population import ParticlePopulation, SPECIES, seed_neutral_population
from .pic_step import CollisionModels, advance_particles
from .rf_waveform import RFWaveform


CHECKPOINT_VERSION = 1
PARTICLE_ARRAYS = (
    "ids", "parent_ids", "species", "positions_m", "velocities_m_per_s",
    "weights", "birth_times_s", "collision_depths",
)
MAX_PARTICLES = 100_000
MAX_EVENTS_PER_STEP = 100_000


def _atomic_json(path, payload):
    """Replace a JSON file atomically using a temporary file in its directory."""
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False,
    ) as temporary:
        name = Path(temporary.name)
        try:
            json.dump(payload, temporary, allow_nan=False)
            temporary.write("\n")
            temporary.close()
            os.replace(name, path)
        finally:
            name.unlink(missing_ok=True)


def _version_hash():
    """Hash package sources to detect incompatible checkpoint restarts."""
    package = Path(__file__).resolve().parents[1]
    digest = sha256()
    for path in sorted(package.rglob("*.py")):
        digest.update(path.relative_to(package).as_posix().encode())
        digest.update(sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _population_from_checkpoint(arrays, next_id):
    """Restore particle arrays with their expected shapes and dtypes."""
    population = ParticlePopulation()
    for name in PARTICLE_ARRAYS:
        template = getattr(population, name)
        data = np.asarray(arrays[name], dtype=template.dtype)
        setattr(population, name, data.reshape((-1, *template.shape[1:])))
    population.next_id = next_id
    return population


def run_particles(
    config, results_dir, *, ion_data_path=None, collisionless=False, materials=None,
    resume=False, steps=None, checkpoint_every_steps=100,
    max_particles=MAX_PARTICLES, max_events=MAX_EVENTS_PER_STEP, track_id_stride=10,
):
    """Run or resume from an accepted field step and return a compact summary.

    The optional step budget allows a run to pause without changing its clock.
    The checkpoint owns the event history so resumption cannot append duplicate hits.
    """
    if MPI.COMM_WORLD.size != 1:
        raise ValueError("the PIC runner supports one MPI rank")
    if steps is not None and (type(steps) is not int or steps < 0):
        raise ValueError("steps must be a nonnegative integer")
    for name, value in (
        ("checkpoint_every_steps", checkpoint_every_steps),
        ("max_particles", max_particles), ("max_events", max_events),
        ("track_id_stride", track_id_stride),
    ):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if collisionless and ion_data_path is not None:
        raise ValueError("ion data cannot be supplied for a collisionless run")

    directory = Path(results_dir)
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = directory / "checkpoint.json"
    if resume != checkpoint.is_file():
        raise ValueError("resume requires an existing checkpoint; a fresh run needs a new directory")
    mesh_path = directory / "magnetron.msh"

    if not resume:
        MagnetronMesh(MagnetronGeometry(config.geometry), config.mesh).generate(mesh_path)

    mesh_data = gmsh.read_from_msh(str(mesh_path), MPI.COMM_WORLD, gdim=2)
    gas_mesh = GasMesh(
        mesh_data.mesh, mesh_data.cell_tags, mesh_data.physical_groups,
        config.pic.out_of_plane_depth_m,
    )
    electrostatic = PICElectrostaticSolver.from_tagged_conductors(
        gas_mesh, mesh_data.cell_tags, mesh_data.physical_groups, config.electric.eps_r_air,
    )
    argon = ArgonGas(config.gas["pressure_pa"], config.gas["temperature_k"])
    electrons = None if collisionless else make_argon_collision_data()
    ions = None if ion_data_path is None else load_ion_argon_data(ion_data_path)
    models = CollisionModels(argon.number_density(), argon.temperature_k, electrons, ions)

    materials = dict(materials or {})
    unknown_surfaces = set(materials) - {
        b.surface_id for b in gas_mesh.boundaries if b.particle_boundary != "exit"
    }
    if unknown_surfaces:
        raise ValueError(f"material assignments do not match mesh surfaces: {sorted(unknown_surfaces)}")

    manifest = {
        "version": CHECKPOINT_VERSION,
        "code_sha256": _version_hash(),
        "mesh_sha256": sha256(mesh_path.read_bytes()).hexdigest(),
        "config": asdict(config),
        "diagnostics": {"version": 1, "phase_zero": "sine crosses zero rising", "phase_units": "cycles [0,1)", "track_sampling": "particle ID divisible by track_id_stride", "track_id_stride": track_id_stride, "observation_start_s": 0.0, "cell_energy_sample": "all electrons at output steps"},
        "surface_patches": {str(b.patch_id): {"surface_id": b.surface_id, "area_m2": b.area_m2} for b in gas_mesh.boundaries},
        "surface_materials": {name: asdict(model) for name, model in materials.items()},
        "impact_batches": {"directory": "impact_batches", "commit_rule": "only batches with step <= checkpoint steps are committed"},
        "electron_collisions": bundled_argon_provenance() if electrons is not None else None,
        "ion_collisions": None if ions is None else {
            "source": ions.source, "version": ions.version, "sha256": ions.data_sha256,
            "energy_convention": ions.energy_convention, "out_of_range_policy": COVERAGE_POLICY,
        },
    }
    fingerprint = sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    launch_rng = np.random.default_rng(config.simulation["launch_seed"])
    rng = np.random.default_rng(config.simulation["collision_seed"])

    if resume:
        state = json.loads(checkpoint.read_text(encoding="utf-8"))
        if state["fingerprint"] != fingerprint:
            raise ValueError("checkpoint configuration, code, mesh or collision data has changed")
        population = _population_from_checkpoint(state.pop("particles"), state.pop("next_id"))
        launch_rng.bit_generator.state = state.pop("launch_rng")
        rng.bit_generator.state = state.pop("collision_rng")
        if len(population) > max_particles:
            raise ValueError("checkpoint population exceeds the requested particle limit")
    else:
        population, seed = seed_neutral_population(
            gas_mesh, config.pic, launch_rng, rng, max_pairs=max_particles // 2
        )
        state = {
            "fingerprint": fingerprint, "time_s": 0.0, "steps": 0, "seed": asdict(seed),
            "impacts": [], "fast_neutrals": [], "collisions": {}, "outside_coverage": {},
            "wall_charge_c": {}, "exit_charge_c": 0.0, "samples": [],
            "step_budgets": [], "collision_events": [],
        }

    def save():
        _atomic_json(checkpoint, {
            **state,
            "particles": {name: getattr(population, name).tolist() for name in PARTICLE_ARRAYS},
            "next_id": population.next_id,
            "launch_rng": launch_rng.bit_generator.state,
            "collision_rng": rng.bit_generator.state,
        })
        patch_areas = {str(boundary.patch_id): boundary.area_m2
                       for boundary in gas_mesh.boundaries}
        flux = {}
        if state["time_s"] > 0:
            flux = {
                species: impact_flux(state["impacts"], patch_areas, 0.0, state["time_s"], species)
                for species in ("electron", "argon_ion")
            }
        _atomic_json(directory / "diagnostics.json", {
            "version": 1,
            "surface_flux": flux,
            "observation_start_s": 0.0,
            "observation_end_s": state["time_s"],
            "impacts": state["impacts"],
            "samples": state["samples"],
            "step_budgets": state["step_budgets"],
            "collision_events": state["collision_events"],
            "wall_charge_c": state["wall_charge_c"],
            "exit_charge_c": state["exit_charge_c"],
            "collisions": state["collisions"],
            "outside_coverage": state["outside_coverage"],
        })

    batch_dir = directory / "impact_batches"
    batch_dir.mkdir(exist_ok=True)
    _atomic_json(directory / "manifest.json", manifest)
    waveform = RFWaveform(
        config.electric.frequency_hz, config.electric.rf_voltage_peak_v,
        config.electric.initial_bias_voltage,
    )
    magnetic = MagnetostaticSimulation(mesh_path, config.magnetic).solve(
        directory / "magnetic", mesh_data=mesh_data
    )
    ground = config.electric.ground_voltage_v

    def solve_field():
        voltages = dict.fromkeys(electrostatic.electrode_dofs, ground)
        voltages["Target"] = waveform.voltage(state["time_s"])
        charge_load = electrostatic.deposit(
            population.positions_m, population.charges_c, population.weights
        )
        return electrostatic.solve(charge_load, voltages)

    dt = config.pic.time_step_s
    duration = config.simulation["duration_s"]
    # Record on step boundaries without changing the integration timestep.
    stride = max(1, int(np.ceil((config.pic.output_interval_s or dt) / dt)))
    remaining_steps = steps
    save()

    while state["time_s"] < duration and (remaining_steps is None or remaining_steps > 0):
        time = state["time_s"]
        index = state["steps"]
        stop = min(duration, (index + 1) * dt)

        # A failed trial must replay from the last accepted particle and RNG state.
        saved_rng = rng.bit_generator.state
        try:
            if stop <= time:
                raise RuntimeError(f"field step cannot advance time at {time:.9g} s")
            electric = solve_field()

            def field_at(x, y, _time):
                position = np.array([x, y])
                electric_field = electrostatic.electric_field(electric, position)
                cell = gas_mesh.locate_gas_cell(x, y)
                point = np.array([x, y, 0.0])
                bx = magnetic.bx.eval(point, [cell]).item()
                by = magnetic.by.eval(point, [cell]).item()
                return (*electric_field, bx, by, 0.0)

            accepted = advance_particles(
                population, time, stop, gas_mesh, field_at, models, materials, rng,
                max_events=max_events, max_particles=max_particles,
            )
        except Exception:
            rng.bit_generator.state = saved_rng
            save()
            raise

        if index % stride == 0:
            cells = [gas_mesh.locate_gas_cell(*position) for position in population.positions_m]
            moments = []
            electron_samples = []
            tracks = []
            for cell in sorted(set(cells)):
                indices = np.flatnonzero(np.asarray(cells) == cell)
                for species in ("electron", "argon_ion"):
                    selected = indices[population.species[indices] == species]
                    if len(selected) == 0:
                        continue
                    charge, mass = SPECIES[species]
                    values = velocity_moments(
                        population.velocities_m_per_s[selected], population.weights[selected],
                        mass, gas_mesh.cell_volumes_m3[cell],
                    )
                    values.update({"cell_id": int(cell), "species": species})
                    values["current_density_a_per_m2"] = (
                        charge * values["density_per_m3"] * np.asarray(values["drift_m_per_s"])
                    ).tolist()
                    moments.append(values)
                    if species == "electron":
                        for particle in selected:
                            velocity = population.velocities_m_per_s[particle]
                            electron_samples.append({
                                "cell_id": int(cell),
                                "energy_ev": float(0.5 * mass * np.dot(velocity, velocity) / ELEMENTARY_CHARGE),
                                "weight": float(population.weights[particle]),
                            })
            for particle in np.flatnonzero(population.ids % track_id_stride == 0):
                tracks.append({
                    "id": int(population.ids[particle]),
                    "parent_id": int(population.parent_ids[particle]),
                    "species": str(population.species[particle]),
                    "position_m": population.positions_m[particle].tolist(),
                    "velocity_m_per_s": population.velocities_m_per_s[particle].tolist(),
                    "weight": float(population.weights[particle]),
                })
            # Estimate sheath location from cell densities along the target centerline.
            start_y = config.geometry.target_thickness_m
            end_y = float(gas_mesh.domain.geometry.x[:, 1].max())
            distances = np.linspace(1e-9, end_y - start_y, 128)
            density_by_cell = {
                (entry["cell_id"], entry["species"]): entry["density_per_m3"]
                for entry in moments
            }
            electron_profile = []
            ion_profile = []
            for distance in distances:
                cell = gas_mesh.locate_gas_cell(0.0, start_y + distance)
                electron_profile.append(density_by_cell.get((cell, "electron"), 0.0))
                ion_profile.append(density_by_cell.get((cell, "argon_ion"), 0.0))
            sheath_edges = {
                str(threshold): sheath_edge_from_profile(
                    distances, electron_profile, ion_profile, threshold
                )
                for threshold in (0.1, 0.5)
            }
            state["samples"].append({
                "time_s": time, "phase_cycles": float(rf_phase(time, config.electric.frequency_hz)),
                "target_voltage_v": waveform.voltage(time),
                "live_particles": len(population), "field_energy_j": electric.field_energy_j,
                "electrode_charge_c": electric.electrode_charge_c,
                "potential_v": electric.potential.x.array.tolist(),
                "moments": moments, "electron_energies": electron_samples, "tracks": tracks,
                "sheath_edge_distance_m": sheath_edges,
            })
        kinetic_before = float(
            np.sum(0.5 * population.masses_kg * population.weights
                   * np.sum(population.velocities_m_per_s ** 2, axis=1))
        )
        charge_before = float(np.dot(population.charges_c, population.weights))
        population = accepted.population
        kinetic_after = float(
            np.sum(0.5 * population.masses_kg * population.weights
                   * np.sum(population.velocities_m_per_s ** 2, axis=1))
        )
        charge_after = float(np.dot(population.charges_c, population.weights))
        state["time_s"] = stop
        state["steps"] += 1
        state["collision_events"].extend(accepted.collision_events)
        batch_impacts = []
        for impact in accepted.impacts:
            impact_data = asdict(impact)
            impact_data["collision_history"] = [event for event in state["collision_events"] if event["particle_id"] == impact.particle_id and event["time_s"] <= impact.time_s]
            impact_data["phase_cycles"] = float(rf_phase(impact.time_s, config.electric.frequency_hz))
            state["impacts"].append(impact_data)
            batch_impacts.append(impact_data)
            if impact.outcome == "exit":
                state["exit_charge_c"] += impact.weight * SPECIES[impact.species][0]
            else:
                name = impact.boundary.surface_id
                wall_charge = state["wall_charge_c"]
                wall_charge[name] = wall_charge.get(name, 0.0) + impact.charge_to_surface_c
        _atomic_json(batch_dir / f"step-{state['steps']:012d}.json", {
            "step": state["steps"], "start_s": time, "end_s": stop, "impacts": batch_impacts,
        })
        state["step_budgets"].append({
            "start_s": time, "end_s": stop,
            "electric_work_j": dict(accepted.electric_work_j),
            "mean_electric_power_w": {key: value / (stop - time) for key, value in accepted.electric_work_j.items()},
            "collision_energy_loss_j": accepted.collision_energy_loss_j,
            "kinetic_before_j": kinetic_before,
            "kinetic_after_j": kinetic_after,
            "charge_residual_c": charge_after - charge_before + sum(
                impact.charge_to_surface_c
                if impact.outcome != "exit" else impact.weight * SPECIES[impact.species][0]
                for impact in accepted.impacts
            ),
            "particle_energy_residual_j": (
                kinetic_after - kinetic_before - sum(accepted.electric_work_j.values())
                + accepted.collision_energy_loss_j
                + sum(impact.kinetic_energy_to_surface_j for impact in accepted.impacts)
                + sum(impact.energy_ev * ELEMENTARY_CHARGE * impact.weight
                      for impact in accepted.impacts if impact.outcome == "exit")
            ),
            "wall_kinetic_energy_j": sum(impact.kinetic_energy_to_surface_j for impact in accepted.impacts),
            "exit_kinetic_energy_j": sum(
                impact.energy_ev * ELEMENTARY_CHARGE * impact.weight
                for impact in accepted.impacts if impact.outcome == "exit"
            ),
        })
        state["fast_neutrals"].extend(accepted.fast_neutrals)
        for name in ("collisions", "outside_coverage"):
            counts = Counter(state[name])
            counts.update(getattr(accepted, name))
            state[name] = dict(counts)
        if remaining_steps is not None:
            remaining_steps -= 1
        if state["steps"] % checkpoint_every_steps == 0:
            save()
    save()

    final = solve_field()
    live_charge = float(np.dot(population.charges_c, population.weights))
    charge_balance = live_charge + state["exit_charge_c"] + sum(state["wall_charge_c"].values())
    summary = {
        "time_s": state["time_s"], "steps": state["steps"], "live_particles": len(population),
        "target_voltage_v": waveform.voltage(state["time_s"]),
        "field_energy_j": final.field_energy_j, "electrode_charge_c": final.electrode_charge_c,
        "impact_count": len(state["impacts"]), "collisions": state["collisions"],
        "outside_coverage": state["outside_coverage"], "wall_charge_c": state["wall_charge_c"],
        "live_charge_c": live_charge, "exit_charge_c": state["exit_charge_c"],
        "charge_balance_c": charge_balance,
        "ion_collisions_enabled": ions is not None, "electron_collisions_enabled": electrons is not None,
    }
    _atomic_json(directory / "summary.json", summary)
    return summary


def main(argv=None):
    """Load the configuration and run or resume the command-line simulation."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config-dir", type=Path)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--ion-data", type=Path, help="documented Ar+–Ar cross-section JSON")
    parser.add_argument("--collisionless", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--steps", type=int, help="pause after this many accepted steps")
    parser.add_argument("--track-id-stride", type=int, default=10, help="record particles whose ID is divisible by this value")
    args = parser.parse_args(argv)
    summary = run_particles(
        load_config(args.config_dir), args.results,
        ion_data_path=args.ion_data, collisionless=args.collisionless,
        resume=args.resume, steps=args.steps, track_id_stride=args.track_id_stride,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
