"""Tabulated electron and ion collision cross sections."""

from dataclasses import dataclass

import numpy as np


@dataclass
class CrossSectionTable:
    """Tabulated cross section in square metres versus energy in eV."""
    energy_ev: np.ndarray
    sigma_m2: np.ndarray

    def __post_init__(self):
        self.energy_ev = np.asarray(self.energy_ev, dtype=float)
        self.sigma_m2 = np.asarray(self.sigma_m2, dtype=float)
        self.validate()

    def validate(self) -> None:
        """Require finite, nonnegative tables with strictly increasing energies."""
        if self.energy_ev.ndim != 1 or self.sigma_m2.ndim != 1:
            raise ValueError("Cross-section data must be one-dimensional.")

        if len(self.energy_ev) != len(self.sigma_m2) or len(self.energy_ev) < 2:
            raise ValueError("Invalid cross-section table.")

        if not np.all(np.isfinite(self.energy_ev)) or not np.all(
            np.isfinite(self.sigma_m2)
        ):
            raise ValueError("Cross-section data must contain only finite values.")

        if np.any(np.diff(self.energy_ev) <= 0):
            raise ValueError("Energy values must be strictly increasing.")

        if np.any(self.energy_ev < 0) or np.any(self.sigma_m2 < 0):
            raise ValueError("Energy and cross sections must be nonnegative.")

    def get(self, energy_ev: float) -> float:
        """Linearly interpolate within the table; return zero outside it."""
        return float(
            np.interp(
                energy_ev,
                self.energy_ev,
                self.sigma_m2,
                left=0.0,
                right=0.0,
            )
        )


@dataclass
class ExcitationChannel:
    """One excitation process and its threshold in eV."""

    name: str
    threshold_ev: float
    cross_section: CrossSectionTable


@dataclass
class ArgonCollisionData:
    """Electron–argon cross sections and excitation/ionization thresholds."""

    elastic: CrossSectionTable
    excitations: list[ExcitationChannel]
    ionization: CrossSectionTable
    ionization_threshold_ev: float

    def __post_init__(self):
        if not self.excitations:
            raise ValueError("At least one argon excitation channel is required.")

        channels = [
            (self.elastic, 0.0),
            *((channel.cross_section, channel.threshold_ev) for channel in self.excitations),
            (self.ionization, self.ionization_threshold_ev),
        ]
        for table, threshold in channels:
            if not np.isfinite(threshold) or threshold < 0:
                raise ValueError("Invalid collision threshold.")
            if max(threshold, table.energy_ev[0]) > table.energy_ev[-1]:
                raise ValueError("Collision threshold exceeds the table range.")
