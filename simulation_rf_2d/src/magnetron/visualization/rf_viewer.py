"""Render an RF cycle and its peak field snapshot."""
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import Normalize, TwoSlopeNorm
import numpy as np
from .plotting import _interpolate_field
from ..simulation.rf_waveform import RFWaveform

def save_rf_field_animation(electric, magnetic, config, output_dir, *, frames=60, fps=15):
    """Save a looping GIF and a peak-field PNG from the computed field maps."""
    if frames < 4 or fps <= 0:
        raise ValueError("At least four frames and a positive frame rate are required.")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    points = electric.domain.geometry.x[:, :2]
    x = np.linspace(points[:, 0].min(), points[:, 0].max(), 120)
    y = np.linspace(points[:, 1].min(), points[:, 1].max(), 100)
    xx, yy = np.meshgrid(x, y)
    potential = _interpolate_field(electric, electric.potential, x, y)
    ex = _interpolate_field(electric, electric.ex, x, y)
    ey = _interpolate_field(electric, electric.ey, x, y)
    bx = _interpolate_field(magnetic, magnetic.bx, x, y)
    by = _interpolate_field(magnetic, magnetic.by, x, y)
    emag, bmag = np.hypot(ex, ey), np.hypot(bx, by)
    waveform = RFWaveform(config.electric.frequency_hz, config.electric.rf_voltage_peak_v,
                          config.electric.initial_bias_voltage,
                          config.field_updates["electric"]["enabled"])
    amplitude = waveform.peak_voltage if waveform.enabled else 0.0
    peak_phase = 0.25 if abs(waveform.bias_voltage + amplitude) >= abs(waveform.bias_voltage - amplitude) else 0.75
    max_voltage = max(abs(waveform.bias_voltage + amplitude), abs(waveform.bias_voltage - amplitude))
    ground = config.electric.ground_voltage_v
    extent = max(float(np.nanmax(np.abs(potential))) * max_voltage, np.finfo(float).eps)
    emax = max(float(np.nanmax(emag)) * max_voltage, np.finfo(float).eps)
    bmax = max(float(np.nanmax(bmag)), np.finfo(float).eps)

    fig, (ax_p, ax_e, ax_b) = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
    initial = waveform.voltage(0)
    potential_image = ax_p.pcolormesh(xx, yy, ground + initial * potential, shading="auto",
                                      cmap="coolwarm", norm=TwoSlopeNorm(vmin=ground-extent, vcenter=ground, vmax=ground+extent))
    electric_image = ax_e.pcolormesh(xx, yy, abs(initial) * emag, shading="auto",
                                     cmap="inferno", norm=Normalize(vmin=0, vmax=emax))
    magnetic_image = ax_b.pcolormesh(xx, yy, bmag, shading="auto",
                                     cmap="viridis", norm=Normalize(vmin=0, vmax=bmax))
    stride = (slice(None, None, 8), slice(None, None, 8))
    arrows = ax_e.quiver(xx[stride], yy[stride], (initial * ex)[stride], (initial * ey)[stride],
                         color="white", scale=emax * 18)
    ax_b.quiver(xx[stride], yy[stride], bx[stride], by[stride], color="white", scale=bmax * 18)
    fig.colorbar(potential_image, ax=ax_p, label="Potential [V]")
    fig.colorbar(electric_image, ax=ax_e, label="|E| [V/m]")
    fig.colorbar(magnetic_image, ax=ax_b, label="|B| [T]")
    for axis, name in ((ax_p, "Electric potential"), (ax_e, "Electric field"), (ax_b, "Magnetic field")):
        axis.set(title=name, xlabel="x [m]", ylabel="y [m]")
        axis.set_aspect("equal")
    title = fig.suptitle("")

    def update(phase):
        time = phase / waveform.frequency_hz
        voltage = waveform.voltage(time)
        potential_image.set_array(np.ma.masked_invalid(ground + voltage * potential).ravel())
        electric_image.set_array(np.ma.masked_invalid(abs(voltage) * emag).ravel())
        arrows.set_UVC(np.ma.masked_invalid((voltage * ex)[stride]),
                       np.ma.masked_invalid((voltage * ey)[stride]))
        title.set_text(f"RF phase {phase * 360:.0f}°  |  time {time * 1e12:.0f} ps  |  target-to-ground {voltage:.1f} V")
        return potential_image, electric_image, arrows, title

    try:
        update(peak_phase)
        peak_file = output_dir / "rf_peak_fields.png"
        fig.savefig(peak_file, dpi=140)
        animation = FuncAnimation(fig, update, frames=np.arange(frames) / frames,
                                  interval=1000 / fps, blit=False)
        gif_file = output_dir / "rf_fields.gif"
        animation.save(gif_file, writer=PillowWriter(fps=fps), dpi=100)
    finally:
        plt.close(fig)
    return peak_file, gif_file
