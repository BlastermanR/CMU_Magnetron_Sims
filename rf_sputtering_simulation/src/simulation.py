"""Python interface to the RF simulation library."""

import ctypes
import os
import sys
import weakref
from enum import IntEnum
from pathlib import Path

from config.loader import Configuration


class Field(IntEnum):
    CHARGE_C = 0
    POTENTIAL_V = 1
    ELECTRIC_X_V_PER_M = 2
    ELECTRIC_Y_V_PER_M = 3
    MAGNETIC_X_T = 4
    MAGNETIC_Y_T = 5


class _NativeConfig(ctypes.Structure):
    _fields_ = [
        ("duration_s", ctypes.c_double),
        ("time_step_s", ctypes.c_double),
        ("output_interval_s", ctypes.c_double),
        ("out_of_plane_depth_m", ctypes.c_double),
        ("initial_density_per_m3", ctypes.c_double),
        ("macro_particle_weight", ctypes.c_double),
        ("electron_temperature_ev", ctypes.c_double),
        ("ion_temperature_ev", ctypes.c_double),
        ("pressure_pa", ctypes.c_double),
        ("gas_temperature_k", ctypes.c_double),
        ("frequency_hz", ctypes.c_double),
        ("rf_voltage_peak_v", ctypes.c_double),
        ("initial_bias_voltage", ctypes.c_double),
        ("ground_voltage_v", ctypes.c_double),
        ("eps_r_air", ctypes.c_double),
        ("remanence_t", ctypes.c_double),
        ("mu_r_air", ctypes.c_double),
        ("mu_r_magnet", ctypes.c_double),
        ("mu_r_backing", ctypes.c_double),
        ("launch_seed", ctypes.c_uint64),
        ("collision_seed", ctypes.c_uint64),
        ("particle_x_min_m", ctypes.c_double),
        ("particle_x_max_m", ctypes.c_double),
        ("particle_y_min_m", ctypes.c_double),
        ("particle_y_max_m", ctypes.c_double),
    ]

    @classmethod
    def from_config(cls, config: Configuration):
        pic, drive, magnetic = config.pic, config.electric, config.magnetic
        return cls(
            config.simulation["duration_s"], pic.time_step_s, pic.output_interval_s or 0.0,
            pic.out_of_plane_depth_m, pic.initial_density_per_m3, pic.macro_particle_weight,
            pic.electron_temperature_ev, pic.ion_temperature_ev, config.gas["pressure_pa"],
            config.gas["temperature_k"], drive.frequency_hz, drive.rf_voltage_peak_v,
            drive.initial_bias_voltage, drive.ground_voltage_v, drive.eps_r_air,
            magnetic.remanence_t, magnetic.mu_r_air, magnetic.mu_r_magnet, magnetic.mu_r_backing,
            _uint64(config.simulation["launch_seed"], "launch_seed"),
            _uint64(config.simulation["collision_seed"], "collision_seed"),
            config.particle_box.x_min_m, config.particle_box.x_max_m,
            config.particle_box.y_min_m, config.particle_box.y_max_m,
        )


class ParticleBox(ctypes.Structure):
    _fields_ = [(name, ctypes.c_double) for name in
                ("x_min_m", "x_max_m", "y_min_m", "y_max_m")]


class Progress(ctypes.Structure):
    _fields_ = [
        ("completed_steps", ctypes.c_uint64),
        ("time_s", ctypes.c_double),
        ("duration_s", ctypes.c_double),
    ]


class Diagnostics(ctypes.Structure):
    _fields_ = [
        ("live_particle_count", ctypes.c_uint64),
        ("collision_count", ctypes.c_uint64),
        ("impact_count", ctypes.c_uint64),
        ("live_charge_c", ctypes.c_double),
        ("charge_residual_c", ctypes.c_double),
        ("field_energy_j", ctypes.c_double),
        ("particle_kinetic_energy_j", ctypes.c_double),
        ("particle_energy_residual_j", ctypes.c_double),
    ]


class Particle(ctypes.Structure):
    _fields_ = [
        ("id", ctypes.c_uint64),
        ("species", ctypes.c_int32),
        ("position_m", ctypes.c_double * 2),
        ("velocity_m_per_s", ctypes.c_double * 3),
        ("weight", ctypes.c_double),
    ]


class Impact(ctypes.Structure):
    _fields_ = [
        ("particle_id", ctypes.c_uint64),
        ("species", ctypes.c_int32),
        ("boundary_tag", ctypes.c_int32),
        ("time_s", ctypes.c_double),
        ("position_m", ctypes.c_double * 2),
        ("energy_ev", ctypes.c_double),
        ("incidence_angle_deg", ctypes.c_double),
        ("weight", ctypes.c_double),
        ("charge_to_surface_c", ctypes.c_double),
    ]


def _uint64(value: int, name: str) -> int:
    if type(value) is not int or not 0 <= value < 2**64:
        raise ValueError(f"{name} must be an integer between 0 and 2**64 - 1")
    return value


def _bind(library, name, result, *args):
    function = getattr(library, name)
    function.argtypes = list(args)
    function.restype = result
    return function


def _load_library(library_path: str | Path | None):
    if library_path is None:
        build_dir = Path(__file__).resolve().parents[2] / "simulation_kernel_2D" / "build"
        if sys.platform == "win32":
            filename = "simulation_kernel_2D.dll"
        elif sys.platform == "darwin":
            filename = "libsimulation_kernel_2D.dylib"
        else:
            filename = "libsimulation_kernel_2D.so"
        library_path = build_dir / filename

    library_path = Path(library_path).resolve()
    if not library_path.is_file():
        raise FileNotFoundError(
            f"Simulation library not found at {library_path}. "
            "Build it with make in simulation_kernel_2D."
        )

    return ctypes.CDLL(str(library_path))


class Simulation:
    """Own a native simulation handle. Use as a context manager to close it."""

    def __init__(
        self,
        config: Configuration,
        mesh_path: str | Path,
        *,
        library_path: str | Path | None = None,
    ):
        self._library = _load_library(library_path)
        library = self._library

        # Confirm that the loaded native library matches this Python wrapper.
        if _bind(library, "rf_abi_version", ctypes.c_uint32)() != 2:
            raise RuntimeError("Unsupported RF simulation library ABI. Rebuild the library.")

        # Reuse these ctypes definitions when declaring the native functions below.
        handle = ctypes.c_void_p
        status = ctypes.c_int
        count = ctypes.POINTER(ctypes.c_size_t)

        # Declare the native API used by this wrapper.
        _bind(library, "rf_status_message", ctypes.c_char_p, status)
        _bind(
            library,
            "rf_create",
            status,
            ctypes.POINTER(_NativeConfig),
            ctypes.c_char_p,
            ctypes.POINTER(handle),
        )
        _bind(library, "rf_destroy", None, handle)
        _bind(library, "rf_advance", status, handle, ctypes.c_uint64)
        _bind(library, "rf_get_progress", status, handle, ctypes.POINTER(Progress))
        _bind(library, "rf_get_particle_box", status, handle, ctypes.POINTER(ParticleBox))
        _bind(library, "rf_get_diagnostics", status, handle, ctypes.POINTER(Diagnostics))
        _bind(
            library,
            "rf_get_field",
            status,
            handle,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_size_t,
            count,
        )
        _bind(
            library,
            "rf_get_particles",
            status,
            handle,
            ctypes.POINTER(Particle),
            ctypes.c_size_t,
            count,
        )
        _bind(
            library,
            "rf_read_impacts",
            status,
            handle,
            ctypes.c_uint64,
            ctypes.POINTER(Impact),
            ctypes.c_size_t,
            count,
        )
        _bind(library, "rf_save_checkpoint", status, handle, ctypes.c_char_p)
        _bind(library, "rf_load_checkpoint", status, handle, ctypes.c_char_p)

        # Create the native simulation and arrange for cleanup if the object is
        # garbage-collected without an explicit call to close().
        self._handle = handle()
        settings = _NativeConfig.from_config(config)
        self._check(
            library.rf_create(
                ctypes.byref(settings),
                os.fsencode(Path(mesh_path).resolve()),
                ctypes.byref(self._handle),
            )
        )
        self._destroy = weakref.finalize(self, library.rf_destroy, self._handle)

    def _check(self, status):
        if status == 0:
            return
        message = self._library.rf_status_message(status).decode("utf-8")
        exception = {1: ValueError, 2: NotImplementedError}.get(status, RuntimeError)
        raise exception(message)

    def _call(self, function, *args):
        if not self._destroy.alive:
            raise RuntimeError("Simulation is closed")
        self._check(function(self._handle, *args))

    def close(self):
        self._destroy()

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()

    def advance(self, max_steps: int):
        self._call(self._library.rf_advance, _uint64(max_steps, "max_steps"))

    def progress(self) -> Progress:
        result = Progress()
        self._call(self._library.rf_get_progress, ctypes.byref(result))
        return result

    def diagnostics(self) -> Diagnostics:
        result = Diagnostics()
        self._call(self._library.rf_get_diagnostics, ctypes.byref(result))
        return result

    def particle_box(self) -> ParticleBox:
        result = ParticleBox()
        self._call(self._library.rf_get_particle_box, ctypes.byref(result))
        return result

    def _read_array(self, function, element_type, *args):
        count = ctypes.c_size_t()
        self._call(function, *args, None, 0, ctypes.byref(count))
        result = (element_type * count.value)()
        if count.value:
            self._call(function, *args, result, len(result), ctypes.byref(count))
        return result[:count.value]

    def field(self, field: Field) -> list[float]:
        return self._read_array(self._library.rf_get_field, ctypes.c_double, Field(field))

    def particles(self) -> list[Particle]:
        return self._read_array(self._library.rf_get_particles, Particle)

    def read_impacts(self, offset: int = 0, limit: int = 1024) -> list[Impact]:
        offset = _uint64(offset, "offset")
        if type(limit) is not int or limit <= 0:
            raise ValueError("limit must be a positive integer")
        result = (Impact * limit)()
        count = ctypes.c_size_t()
        self._call(self._library.rf_read_impacts, offset, result, limit, ctypes.byref(count))
        return result[:count.value]

    def save_checkpoint(self, path: str | Path):
        self._call(self._library.rf_save_checkpoint, os.fsencode(path))

    def load_checkpoint(self, path: str | Path):
        self._call(self._library.rf_load_checkpoint, os.fsencode(path))


def run_simulation(
    config: Configuration, mesh_path: str | Path, *, library_path: str | Path | None = None
) -> None:
    """Run the shared library's no-argument smoke test."""
    library = _load_library(library_path)
    _bind(library, "simulate", None)()
