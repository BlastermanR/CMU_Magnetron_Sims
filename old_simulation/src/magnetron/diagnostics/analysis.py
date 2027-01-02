"""Weighted phase, energy and surface diagnostics for a PIC run."""

import numpy as np

from ..constants import ELEMENTARY_CHARGE


def rf_phase(time_s, frequency_hz):
    """RF phase in cycles, in the half-open interval [0, 1)."""
    return (np.asarray(time_s) * frequency_hz) % 1.0


def velocity_moments(velocities, weights, mass_kg, volume_m3):
    """Return density, drift and scalar random temperature in eV."""
    velocities = np.asarray(velocities, dtype=float).reshape(-1, 3)
    weights = np.asarray(weights, dtype=float)
    if weights.shape != (len(velocities),) or np.any(weights <= 0):
        raise ValueError("positive weights are required for every velocity")
    if not np.isfinite(volume_m3) or volume_m3 <= 0:
        raise ValueError("volume must be positive")
    total = weights.sum()
    if total == 0:
        return {"density_per_m3": 0.0, "drift_m_per_s": [0.0] * 3, "temperature_ev": 0.0}
    drift = np.average(velocities, axis=0, weights=weights)
    random_speed_squared = np.sum((velocities - drift) ** 2, axis=1)
    temperature = mass_kg * np.average(random_speed_squared, weights=weights) / (3 * ELEMENTARY_CHARGE)
    return {
        "density_per_m3": float(total / volume_m3),
        "drift_m_per_s": drift.tolist(),
        "temperature_ev": float(temperature),
    }


def impact_flux(impacts, patch_areas_m2, start_s, end_s, species="argon_ion"):
    """Calculate incident physical flux and net wall charge for each patch."""
    if not np.isfinite(start_s) or not np.isfinite(end_s) or end_s <= start_s:
        raise ValueError("observation interval must have positive duration")
    result = {}
    for patch_id, area in patch_areas_m2.items():
        if not np.isfinite(area) or area <= 0:
            raise ValueError("patch area must be positive")
        selected = [
            event for event in impacts
            if str(event["boundary"]["patch_id"]) == str(patch_id)
            and event["species"] == species
            and start_s <= event["time_s"] < end_s
        ]
        result[str(patch_id)] = {
            "incident_flux_per_m2_s": sum(event["weight"] for event in selected) / (area * (end_s - start_s)),
            "wall_charge_c": sum(event["charge_to_surface_c"] for event in selected),
            "events": len(selected),
        }
    return result


def energy_distribution(energies_ev, weights, bin_edges_ev):
    """Probability density per eV, normalized over the requested energy range."""
    energies = np.asarray(energies_ev, dtype=float)
    weights = np.asarray(weights, dtype=float)
    edges = np.asarray(bin_edges_ev, dtype=float)
    if energies.shape != weights.shape or np.any(weights <= 0):
        raise ValueError("positive weights are required for each energy")
    if len(edges) < 2 or np.any(np.diff(edges) <= 0):
        raise ValueError("energy bin edges must increase")
    counts, _ = np.histogram(energies, bins=edges, weights=weights)
    total = counts.sum()
    density = counts / (total * np.diff(edges)) if total else np.zeros_like(counts, dtype=float)
    return density


def sheath_edge_from_profile(distances_m, electron_density, ion_density, threshold):
    """Return the interpolated edge where ne/ni crosses a chosen threshold.

    Samples start at the target and proceed into the gas. Missing or zero ion
    density terminates the contiguous profile. Return None if there is no
    resolved electron-depleted region or no crossing in the available data.
    """
    distance = np.asarray(distances_m, dtype=float)
    electrons = np.asarray(electron_density, dtype=float)
    ions = np.asarray(ion_density, dtype=float)
    if distance.ndim != 1 or electrons.shape != distance.shape or ions.shape != distance.shape:
        raise ValueError("profile arrays must be one-dimensional and equal length")
    if not 0 < threshold < 1 or np.any(np.diff(distance) <= 0):
        raise ValueError("threshold and profile distances are invalid")
    previous = None
    for location, electron, ion in zip(distance, electrons, ions):
        if not np.isfinite(electron) or not np.isfinite(ion) or ion <= 0:
            break
        ratio = electron / ion
        if previous is None:
            if ratio >= threshold:
                return None
        elif ratio >= threshold:
            before_location, before_ratio = previous
            return float(before_location + (location - before_location) *
                         (threshold - before_ratio) / (ratio - before_ratio))
        previous = (location, ratio)
    return None

def electron_eedf(samples, bin_edges_ev, *, cell_id, phase_start, phase_end):
    """Return a weighted energy density for a cell and half-open phase window.

    Recorded snapshots contribute their particle weights equally. Use regularly
    spaced samples and an observation interval of complete RF cycles for phase
    comparisons. Phase windows do not wrap; split a window at phase zero.
    """
    if not 0 <= phase_start < phase_end <= 1:
        raise ValueError("phase window must lie within [0, 1]")
    selected = [
        electron
        for sample in samples
        if phase_start <= sample["phase_cycles"] < phase_end
        for electron in sample["electron_energies"]
        if electron["cell_id"] == cell_id
    ]
    return energy_distribution(
        [electron["energy_ev"] for electron in selected],
        [electron["weight"] for electron in selected],
        bin_edges_ev,
    )