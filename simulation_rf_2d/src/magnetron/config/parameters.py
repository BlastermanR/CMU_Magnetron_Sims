from dataclasses import dataclass
from math import pi
from typing import ClassVar


@dataclass(frozen=True)
class GeometryParameters:
    target_diameter: float
    target_thickness: float
    magnet_height: float
    inner_magnet_diameter: float
    outer_magnet_diameter: float
    outer_magnet_ring_radius: float
    magnet_to_target_distance: float
    anode_cathode_gap: float
    anode_width: float


@dataclass(frozen=True)
class ElectrostaticParameters:
    target_voltage: float
    ground_voltage: float
    eps_r_air: float
    eps_0: ClassVar[float] = 8.8541878128e-12


@dataclass(frozen=True)
class MeshSettings:
    min_size: float
    max_size: float


@dataclass(frozen=True)
class MagneticParameters:
    remanence: float
    mu_r_air: float
    mu_r_magnet: float
    mu_r_backing: float
    mu_0: ClassVar[float] = 4e-7 * pi
