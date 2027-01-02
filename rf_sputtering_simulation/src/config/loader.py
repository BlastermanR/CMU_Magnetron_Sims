"""Load validated RF simulation and hardware settings."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import yaml

from .parameters import (
    AIR_DOMAIN_HEIGHT_M, AIR_DOMAIN_WIDTH_M, TARGET_BOTTOM_Y_M,
    ElectrostaticParameters, GeometryParameters, MagneticParameters, MeshSettings,
    ParticleBox, PICParameters,
)


@dataclass(frozen=True)
class Configuration:
    """Validated hardware and operating parameters for a PIC run."""

    geometry: GeometryParameters
    magnetic: MagneticParameters
    mesh: MeshSettings
    electric: ElectrostaticParameters
    simulation: dict
    gas: dict
    pic: PICParameters
    particle_box: ParticleBox


def _mapping(value, keys, location):
    """Reject missing and unexpected configuration keys at a given location."""
    if not isinstance(value, dict):
        raise ValueError(f"{location} must be a mapping")
    missing, unknown = set(keys) - value.keys(), value.keys() - set(keys)
    if missing or unknown:
        raise ValueError(f"{location}: missing {sorted(missing)}, unknown {sorted(unknown)}")
    return value


def _number(value, name, *, positive=False, nonnegative=False, integer=False):
    """Validate a finite numeric configuration value and its allowed range."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if integer and not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if positive and value <= 0 or nonnegative and value < 0:
        raise ValueError(f"{name} is outside the allowed range")
    return value


def load_config(config_dir=None):
    """Load YAML files from the project config directory or an explicit directory."""
    root = Path(config_dir) if config_dir is not None else (Path(__file__).resolve().parents[2] / "config")

    def read(name):
        with (root / name).open(encoding="utf-8") as f:
            return yaml.safe_load(f)

    # Read the two configuration files.
    hardware = _mapping(
        read("hardware.yaml"), ("geometry", "magnetic"), "hardware"
    )
    settings = read("simulation.yaml")
    if not isinstance(settings, dict):
        raise ValueError("simulation file must be a mapping")
    settings = dict(settings)
    settings.setdefault("particle_region", {"buffer_below_target_m": 0.003})
    _mapping(settings, ("simulation", "gas", "electric", "mesh", "pic", "particle_region"),
             "simulation file")

    pic_settings = settings["pic"]
    if not isinstance(pic_settings, dict):
        raise ValueError("pic must be a mapping")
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
        ("duration_s", "launch_seed", "collision_seed"),
        "simulation",
    )
    gas = _mapping(
        settings["gas"], ("pressure_pa", "temperature_k", "species"), "gas"
    )
    # Validate geometry, magnetic properties and mesh sizes.
    for group, data in (("geometry", geometry), ("magnetic", magnetic), ("mesh", mesh)):
        for key, value in data.items():
            _number(value, f"{group}.{key}", positive=True)
    if mesh["min_size_m"] > mesh["max_size_m"]:
        raise ValueError("mesh.min_size_m must not exceed mesh.max_size_m")

    region = _mapping(settings["particle_region"], ("buffer_below_target_m",), "particle_region")
    buffer_m = _number(region["buffer_below_target_m"], "particle_region.buffer_below_target_m",
                       nonnegative=True)
    lower = TARGET_BOTTOM_Y_M + geometry["target_thickness_m"] - buffer_m
    if not -AIR_DOMAIN_HEIGHT_M / 2 <= lower < AIR_DOMAIN_HEIGHT_M / 2:
        raise ValueError("particle region lower edge must be inside the field domain")
    particle_box = ParticleBox(-AIR_DOMAIN_WIDTH_M / 2, AIR_DOMAIN_WIDTH_M / 2,
                               lower, AIR_DOMAIN_HEIGHT_M / 2)

    # Validate voltage and time settings.
    for key, value in electric.items():
        _number(value, f"electric.{key}", positive=key in ("eps_r_air", "frequency_hz"), nonnegative=key == "rf_voltage_peak_v")
    for key, value in clock.items():
        _number(
            value,
            f"simulation.{key}",
            positive=key == "duration_s",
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

    return Configuration(
        geometry=GeometryParameters(**geometry),
        magnetic=MagneticParameters(**magnetic),
        mesh=MeshSettings(**mesh),
        electric=ElectrostaticParameters(**electric),
        simulation=clock,
        gas=gas,
        pic=pic,
        particle_box=particle_box,
    )
