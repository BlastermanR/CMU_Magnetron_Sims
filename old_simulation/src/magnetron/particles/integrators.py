"""Time-centered Boris motion for the PIC particle state."""

from math import isfinite

import numpy as np


def _rotate(vx, vy, vz, fields, dt, charge_to_mass):
    """Apply the Boris electric kicks and magnetic rotation over dt seconds."""
    ex, ey, ez, bx, by, bz = fields
    # Boris update applies two electric kicks around a magnetic rotation.
    half = 0.5 * charge_to_mass * dt
    ux, uy, uz = vx + half * ex, vy + half * ey, vz + half * ez

    tx, ty, tz = half * bx, half * by, half * bz
    px = ux + uy * tz - uz * ty
    py = uy + uz * tx - ux * tz
    pz = uz + ux * ty - uy * tx
    scale = 2.0 / (1.0 + tx * tx + ty * ty + tz * tz)

    return (
        ux + scale * (py * tz - pz * ty) + half * ex,
        uy + scale * (pz * tx - px * tz) + half * ey,
        uz + scale * (px * ty - py * tx) + half * ez,
    )


def advance_boris(position_m, velocity_m_per_s, charge_to_mass, start_s,
                  duration_s, field_at):
    """Advance one particle with synchronized position and velocity.

    Both input and returned velocity are at the corresponding position time.
    Drift half an interval, sample E and B at that midpoint, apply the Boris
    kick and drift the remaining half. For a newborn, start_s is its birth
    time and duration_s is the remaining interval. For an impact, advance to
    its event time to obtain the synchronized incoming velocity. Field
    callbacks take (x, y, time_s) and return (Ex, Ey, Ez, Bx, By, Bz).
    """
    position = np.asarray(position_m, dtype=float)
    velocity = np.asarray(velocity_m_per_s, dtype=float)

    if position.shape != (2,) or velocity.shape != (3,):
        raise ValueError("position and velocity must have shapes (2,) and (3,)")
    if not (np.isfinite(position).all() and np.isfinite(velocity).all()
            and isfinite(charge_to_mass) and isfinite(start_s)
            and isfinite(duration_s)):
        raise ValueError("particle state and interval must be finite")
    if duration_s < 0:
        raise ValueError("duration_s must be nonnegative")
    if duration_s == 0:
        return position.copy(), velocity.copy()

    midpoint = position + 0.5 * duration_s * velocity[:2]
    fields = np.asarray(field_at(midpoint[0], midpoint[1], start_s + 0.5 * duration_s),
                        dtype=float)
    if fields.shape != (6,) or not np.isfinite(fields).all():
        raise ValueError("field_at must return six finite field components")

    updated_velocity = np.asarray(
        _rotate(*velocity, fields, duration_s, charge_to_mass), dtype=float
    )
    updated_position = midpoint + 0.5 * duration_s * updated_velocity[:2]
    return updated_position, updated_velocity
