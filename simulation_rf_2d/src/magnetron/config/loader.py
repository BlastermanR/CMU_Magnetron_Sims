"""Load validated RF simulation and hardware settings."""

from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path

import yaml

from .parameters import GeometryParameters, MagneticParameters, MeshSettings, ElectrostaticParameters, PICParameters


@dataclass(frozen=True)
class Configuration:
    geometry: GeometryParameters
    magnetic: MagneticParameters
    mesh: MeshSettings
    electric: ElectrostaticParameters
    simulation: dict
    gas: dict
    electrons: dict
    field_updates: dict = field(default_factory=lambda: {name: {"enabled": False} for name in ("electric", "magnetic")})
    pic: PICParameters | None = None


def _mapping(value, keys, location):
    if not isinstance(value, dict):
        raise ValueError(f"{location} must be a mapping")
    missing, unknown = set(keys) - value.keys(), value.keys() - set(keys)
    if missing or unknown:
        raise ValueError(f"{location}: missing {sorted(missing)}, unknown {sorted(unknown)}")
    return value


def _number(value, name, *, positive=False, nonnegative=False, integer=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if integer and not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if positive and value <= 0 or nonnegative and value < 0:
        raise ValueError(f"{name} is outside the allowed range")
    return value


def load_config(config_dir=None):
    """Load YAML files from the project config directory or an explicit directory."""
    root = Path(config_dir) if config_dir is not None else (Path(__file__).resolve().parents[3] / "config")

    def read(name):
        with (root / name).open(encoding="utf-8") as f:
            return yaml.safe_load(f)

    # Read the two configuration files.
    hardware = _mapping(
        read("hardware.yaml"), ("geometry", "magnetic"), "hardware"
    )
    raw_settings = read("simulation.yaml")
    if isinstance(raw_settings, dict):
        raw_settings = dict(raw_settings)
        raw_settings.setdefault("field_updates", {})
        raw_settings.setdefault("pic", None)
    settings = _mapping(
        raw_settings,
        ("simulation", "gas", "electric", "mesh", "electrons", "field_updates", "pic"),
        "simulation file",
    )

    updates = settings["field_updates"]
    if not isinstance(updates, dict):
        raise ValueError("field_updates must be a mapping")
    unknown = updates.keys() - {"electric", "magnetic", "plasma_feedback"}
    if unknown:
        raise ValueError(f"field_updates: unknown {sorted(unknown)}")
    feedback = updates.get("plasma_feedback", False)
    if not isinstance(feedback, bool):
        raise ValueError("field_updates.plasma_feedback must be a boolean")
    field_updates = {"plasma_feedback": feedback}
    for name in ("electric", "magnetic"):
        entry = updates.get(name, {"enabled": False})
        _mapping(entry, ("enabled",), f"field_updates.{name}")
        if not isinstance(entry["enabled"], bool):
            raise ValueError(f"field_updates.{name}.enabled must be a boolean")
        field_updates[name] = {"enabled": entry["enabled"]}
    if field_updates["magnetic"]["enabled"]:
        raise ValueError("Magnetic field updates are not yet implemented")

    pic = None
    if feedback:
        pic_settings = settings["pic"]
        if not isinstance(pic_settings, dict):
            raise ValueError("pic must be a mapping when plasma feedback is enabled")
        pic_settings = dict(pic_settings)
        pic_settings.setdefault("drive_mode", "prescribed")
        pic_settings.setdefault("output_interval_s", None)
        _mapping(
            pic_settings,
            (
                "time_step_s", "out_of_plane_depth_m", "initial_density_per_m3",
                "macro_particle_weight", "electron_temperature_ev",
                "ion_temperature_ev", "drive_mode", "output_interval_s",
            ),
            "pic",
        )
        for key in (
            "time_step_s", "out_of_plane_depth_m", "initial_density_per_m3",
            "macro_particle_weight", "electron_temperature_ev", "ion_temperature_ev",
        ):
            _number(pic_settings[key], f"pic.{key}", positive=True)
        if pic_settings["output_interval_s"] is not None:
            _number(pic_settings["output_interval_s"], "pic.output_interval_s", positive=True)
        if pic_settings["drive_mode"] != "prescribed":
            raise ValueError("pic.drive_mode must be prescribed")
        pic = PICParameters(**pic_settings)
    elif settings["pic"] is not None:
        raise ValueError("pic settings require field_updates.plasma_feedback: true")

    # Extract and check the hardware sections.
    geometry = _mapping(
        hardware["geometry"],
        (
            "target_diameter_m",
            "target_thickness_m",
            "magnet_height_m",
            "inner_magnet_diameter_m",
            "outer_magnet_diameter_m",
            "outer_magnet_ring_radius_m",
            "magnet_to_target_distance_m",
            "anode_cathode_gap_m",
            "anode_width_m",
        ),
        "geometry",
    )
    magnetic = _mapping(
        hardware["magnetic"],
        ("remanence_t", "mu_r_air", "mu_r_magnet", "mu_r_backing"),
        "magnetic",
    )

    # Extract and check the simulation sections.
    mesh = _mapping(settings["mesh"], ("min_size_m", "max_size_m"), "mesh")
    electric = _mapping(
        settings["electric"],
        ("initial_bias_voltage", "ground_voltage_v", "eps_r_air", "frequency_hz", "rf_voltage_peak_v"),
        "electric",
    )
    clock = _mapping(
        settings["simulation"],
        ("duration_s", "step_s", "launch_seed", "collision_seed"),
        "simulation",
    )
    gas = _mapping(
        settings["gas"], ("pressure_pa", "temperature_k", "species"), "gas"
    )
    electron_settings = settings["electrons"]
    if isinstance(electron_settings, dict):
        electron_settings = dict(electron_settings)
        electron_settings.setdefault("fixed_primary_count", None)
        if "max_live_electrons" not in electron_settings:
            electron_settings["max_live_electrons"] = electron_settings.pop("initial_count", 1000)
    electrons = _mapping(
        electron_settings,
        ("max_live_electrons", "fixed_primary_count", "max_cascade_electrons", "integration", "source"),
        "electrons",
    )
    integration = _mapping(
        electrons["integration"],
        ("method", "max_step_s", "rtol", "atol"),
        "electrons.integration",
    )
    source = _mapping(
        electrons["source"],
        (
            "energy_min_ev",
            "energy_max_ev",
            "angular_std_deg",
            "target_offset_m",
            "edge_margin_m",
        ),
        "electrons.source",
    )

    # Validate geometry, magnetic properties and mesh sizes.
    for group, data in (("geometry", geometry), ("magnetic", magnetic), ("mesh", mesh)):
        for key, value in data.items():
            _number(value, f"{group}.{key}", positive=True)
    if mesh["min_size_m"] > mesh["max_size_m"]:
        raise ValueError("mesh.min_size_m must not exceed mesh.max_size_m")

    # Validate voltage and time settings.
    for key, value in electric.items():
        _number(value, f"electric.{key}", positive=key in ("eps_r_air", "frequency_hz"), nonnegative=key == "rf_voltage_peak_v")
    for key, value in clock.items():
        _number(
            value,
            f"simulation.{key}",
            positive=key in ("duration_s", "step_s"),
            nonnegative=key.endswith("seed"),
            integer=key.endswith("seed"),
        )

    # Validate gas conditions and composition.
    _number(gas["pressure_pa"], "gas.pressure_pa", positive=True)
    _number(gas["temperature_k"], "gas.temperature_k", positive=True)
    species = gas["species"]
    if not isinstance(species, list) or not species:
        raise ValueError("gas.species must be a nonempty list")
    for item in species:
        _mapping(item, ("name", "mole_fraction"), "gas.species entry")
        if not isinstance(item["name"], str) or not item["name"]:
            raise ValueError("gas species name must be a nonempty string")
        _number(item["mole_fraction"], "gas mole_fraction", nonnegative=True)
    if abs(sum(item["mole_fraction"] for item in species) - 1.0) > 1e-9:
        raise ValueError("gas mole fractions must sum to 1")
    if len(species) != 1 or species[0]["name"] != "Ar" or species[0]["mole_fraction"] != 1.0:
        raise ValueError("Only pure Ar is currently supported by the collision model")

    # Validate particle counts and integration settings.
    for key in ("max_live_electrons", "max_cascade_electrons"):
        _number(electrons[key], f"electrons.{key}", positive=True, integer=True)
    fixed_count = electrons["fixed_primary_count"]
    if fixed_count is not None:
        _number(fixed_count, "electrons.fixed_primary_count", positive=True, integer=True)
        if fixed_count > electrons["max_live_electrons"]:
            raise ValueError("electrons.fixed_primary_count must not exceed electrons.max_live_electrons")
    if integration["method"] not in ("boris", "dop853"):
        raise ValueError("electrons.integration.method must be boris or dop853")
    for key in ("max_step_s", "rtol", "atol"):
        _number(integration[key], f"electrons.integration.{key}", positive=True)

    # Validate the electron source distribution.
    for key, value in source.items():
        _number(value, f"electrons.source.{key}", nonnegative=True)
    if source["energy_max_ev"] < source["energy_min_ev"]:
        raise ValueError("source maximum energy must be at least its minimum")
    if 2 * source["edge_margin_m"] >= geometry["target_diameter_m"]:
        raise ValueError("source edge margin leaves no launch region")
    # Build the configuration consumed by the simulation.
    return Configuration(
        geometry=GeometryParameters(**geometry),
        magnetic=MagneticParameters(**magnetic),
        mesh=MeshSettings(**mesh),
        electric=ElectrostaticParameters(**electric),
        simulation=clock,
        gas=gas,
        electrons=electrons,
        field_updates=field_updates,
        pic=pic,
    )
