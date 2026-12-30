"""Load validated RF simulation and hardware settings."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import yaml

from ..parameters import GeometryParameters, MagneticParameters, MeshSettings, ElectrostaticParameters


@dataclass(frozen=True)
class Configuration:
    geometry: GeometryParameters
    magnetic: MagneticParameters
    mesh: MeshSettings
    electric: ElectrostaticParameters
    simulation: dict
    gas: dict
    electrons: dict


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

    hw = _mapping(read("hardware.yaml"), ("geometry", "magnetic"), "hardware")
    sim = _mapping(read("simulation.yaml"), ("simulation", "gas", "electric", "mesh", "electrons"), "simulation file")
    geo = _mapping(hw["geometry"], ("target_diameter", "target_thickness", "magnet_height", "inner_magnet_diameter", "outer_magnet_diameter", "outer_magnet_ring_radius", "magnet_to_target_distance", "anode_cathode_gap", "anode_width"), "geometry")
    mag = _mapping(hw["magnetic"], ("remanence", "mu_r_air", "mu_r_magnet", "mu_r_backing"), "magnetic")
    mesh = _mapping(sim["mesh"], ("min_size", "max_size"), "mesh")
    electric = _mapping(sim["electric"], ("target_voltage", "ground_voltage", "eps_r_air"), "electric")
    clock = _mapping(sim["simulation"], ("duration_s", "step_s", "launch_seed", "collision_seed"), "simulation")
    gas = _mapping(sim["gas"], ("pressure_pa", "temperature_k", "species"), "gas")
    electrons = _mapping(sim["electrons"], ("initial_count", "max_cascade_electrons", "integration", "source"), "electrons")
    integ = _mapping(electrons["integration"], ("method", "max_step_s", "rtol", "atol"), "electrons.integration")
    source = _mapping(electrons["source"], ("energy_min_ev", "energy_max_ev", "angular_std_deg", "target_offset_m", "edge_margin_m"), "electrons.source")
    for group, data in (("geometry", geo), ("magnetic", mag), ("mesh", mesh)):
        for key, value in data.items():
            _number(value, f"{group}.{key}", positive=True)
    if mesh["min_size"] > mesh["max_size"]:
        raise ValueError("mesh.min_size must not exceed mesh.max_size")
    for key, value in electric.items():
        _number(value, f"electric.{key}", positive=key == "eps_r_air")
    for key, value in clock.items():
        _number(value, f"simulation.{key}", positive=key in ("duration_s", "step_s"), nonnegative=key.endswith("seed"), integer=key.endswith("seed"))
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
    for key in ("initial_count", "max_cascade_electrons"):
        _number(electrons[key], f"electrons.{key}", positive=True, integer=True)
    if integ["method"] not in ("boris", "dop853"):
        raise ValueError("electrons.integration.method must be boris or dop853")
    for key in ("max_step_s", "rtol", "atol"):
        _number(integ[key], f"electrons.integration.{key}", positive=True)
    for key, value in source.items():
        _number(value, f"electrons.source.{key}", nonnegative=True)
    if source["energy_max_ev"] < source["energy_min_ev"]:
        raise ValueError("source maximum energy must be at least its minimum")
    if 2 * source["edge_margin_m"] >= geo["target_diameter"]:
        raise ValueError("source edge margin leaves no launch region")
    return Configuration(GeometryParameters(**geo), MagneticParameters(**mag), MeshSettings(**mesh), ElectrostaticParameters(**electric), clock, gas, electrons)
