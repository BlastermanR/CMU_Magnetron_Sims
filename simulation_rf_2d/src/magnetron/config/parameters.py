"""Typed simulation inputs; dimensional names specify their units."""

from dataclasses import dataclass


@dataclass(frozen=True)
class GeometryParameters:
    """Dimensions for the configured magnetron cross-section in metres."""

    target_diameter_m: float
    target_thickness_m: float
    magnet_height_m: float
    inner_magnet_diameter_m: float
    outer_magnet_diameter_m: float
    outer_magnet_ring_radius_m: float
    magnet_to_target_distance_m: float
    anode_cathode_gap_m: float
    anode_width_m: float


@dataclass(frozen=True)
class ElectrostaticParameters:
    """Prescribed RF voltage and relative permittivity."""

    initial_bias_voltage: float
    ground_voltage_v: float
    eps_r_air: float
    frequency_hz: float
    rf_voltage_peak_v: float


@dataclass(frozen=True)
class MeshSettings:
    """Minimum and maximum Gmsh element lengths in metres."""

    min_size_m: float
    max_size_m: float


@dataclass(frozen=True)
class MagneticParameters:
    """Magnet remanence and relative material permeabilities."""

    remanence_t: float
    mu_r_air: float
    mu_r_magnet: float
    mu_r_backing: float


@dataclass(frozen=True)
class PICParameters:
    """PIC timestep, physical macro-particle seed, and recording interval."""

    time_step_s: float
    out_of_plane_depth_m: float
    initial_density_per_m3: float
    macro_particle_weight: float
    electron_temperature_ev: float
    ion_temperature_ev: float
    drive_mode: str = "prescribed"
    output_interval_s: float | None = None