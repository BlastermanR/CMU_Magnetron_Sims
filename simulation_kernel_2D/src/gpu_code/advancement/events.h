#ifndef RF_EVENTS_H
#define RF_EVENTS_H

#include "collisions.h"
#include "push.h"
#include "surfaces.h"

// The first event encountered during one particle time step.
enum class ParticleEventKind { Flight, Collision, Wall, Exit };

// Event data returned to the caller and to the collision/wall record sink.
struct ParticleEvent {
    ParticleEventKind kind;
    double elapsed_s;
    double remaining_depth;
    rf_particle particle;
    rf_impact impact;
    CollisionKind collision;
    rf_particle births[2];
    int birth_count;
    double incident_velocity[3];
};

// Integrate one flight up to its first event. A wall wins a collision tie.
// Gas rates are interpolated in time over the candidate flight.
KOKKOS_INLINE_FUNCTION
bool find_particle_event(
    const FieldGather &fields,
    const ParticleSurfaces &surfaces,
    const ArgonCollisions &gas,
    const rf_particle &particle,
    double start_s,
    double dt_s,
    double optical_depth,
    ParticleEvent &out
) {
    if (!Kokkos::isfinite(dt_s) || dt_s <= 0 || !Kokkos::isfinite(start_s) ||
        !Kokkos::isfinite(optical_depth) || optical_depth < 0 ||
        (particle.species != RF_ELECTRON && particle.species != RF_ARGON_ION)) {
        return false;
    }
    for (int i = 0; i < 3; ++i) {
        if (!Kokkos::isfinite(particle.velocity_m_per_s[i])) {
            return false;
        }
    }
    const double x = particle.position_m[0], y = particle.position_m[1];
    if (!Kokkos::isfinite(x) || !Kokkos::isfinite(y) || !surfaces.contains_height(y) ||
        !Kokkos::isfinite(particle.weight) || particle.weight <= 0) {
        return false;
    }

    ParticleEvent event{};
    event.kind = ParticleEventKind::Flight;
    event.particle = particle;
    const double half_dt = 0.5 * dt_s;
    const double dx = half_dt * particle.velocity_m_per_s[0];
    const double dy = half_dt * particle.velocity_m_per_s[1];
    if (!Kokkos::isfinite(dx) || !Kokkos::isfinite(dy)) {
        return false;
    }
    const double charge = particle.species == RF_ELECTRON
        ? -constants::elementary_charge_c
        : constants::elementary_charge_c;
    const double mass = species_mass_kg(particle.species);
    double flight = dt_s;
    auto hit = surfaces.first_hit(x, y, dx, dy);
    const auto first_drift = hit.fraction <= 1;
    if (first_drift) {
        flight = half_dt * hit.fraction;
        event.particle.position_m[0] = x + hit.fraction * dx;
        event.particle.position_m[1] = y + hit.fraction * dy;
    } else {
        if (!advance_boris(fields, particle, charge / mass, dt_s, event.particle)) {
            return false;
        }
        const double second_dx = half_dt * event.particle.velocity_m_per_s[0];
        const double second_dy = half_dt * event.particle.velocity_m_per_s[1];
        hit = surfaces.first_hit(x + dx, y + dy, second_dx, second_dy);
        if (hit.fraction <= 1) {
            flight = half_dt * (1 + hit.fraction);
            event.particle.position_m[0] = x + dx + hit.fraction * second_dx;
            event.particle.position_m[1] = y + dy + hit.fraction * second_dy;
        }
    }

    const double initial_rate = gas.rate(particle);
    const double final_rate = gas.rate(event.particle);
    const double rate_change = final_rate - initial_rate;
    const double integrated = flight * (initial_rate + 0.5 * rate_change);
    if (!Kokkos::isfinite(integrated)) {
        return false;
    }
    event.elapsed_s = flight;
    event.remaining_depth = optical_depth > integrated ? optical_depth - integrated : 0;
    if (optical_depth < integrated || (hit.fraction > 1 && integrated > 0 && optical_depth == integrated)) {
        double lower = 0, upper = optical_depth == 0 ? 0 : 1;
        for (int i = 0; i < 48; ++i) {
            const double f = 0.5 * (lower + upper);
            if (flight * f * (initial_rate + 0.5 * f * rate_change) < optical_depth) lower = f;
            else upper = f;
        }
        event.elapsed_s = flight * upper;
        const auto &end_v = event.particle.velocity_m_per_s;
        double position[2];
        for (int i = 0; i < 2; ++i) {
            const double t1 = event.elapsed_s < half_dt ? event.elapsed_s : half_dt;
            position[i] = particle.position_m[i] + t1 * particle.velocity_m_per_s[i] +
                          (event.elapsed_s - t1) * end_v[i];
        }
        if (!advance_boris(fields, particle, charge / mass, event.elapsed_s, event.particle)) {
            return false;
        }
        event.particle.position_m[0] = position[0];
        event.particle.position_m[1] = position[1];
        event.kind = ParticleEventKind::Collision;
    } else if (hit.fraction <= 1) {
        event.kind = hit.tag == particle_exit_tag
            ? ParticleEventKind::Exit
            : ParticleEventKind::Wall;
        const auto &v = event.particle.velocity_m_per_s;
        const double speed_sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
        const double cosine = speed_sq > 0 ?
            -(v[0] * hit.nx + v[1] * hit.ny) / Kokkos::sqrt(speed_sq) : 0;
        const double impact_time = start_s + flight;
        const double impact_energy = 0.5 * mass * speed_sq / constants::elementary_charge_c;
        if (!Kokkos::isfinite(impact_time) || !Kokkos::isfinite(impact_energy)) {
            return false;
        }
        event.impact = {
            particle.id, particle.species, hit.tag, impact_time,
            {event.particle.position_m[0], event.particle.position_m[1]},
            impact_energy,
            Kokkos::acos(cosine > 1 ? 1 : (cosine < 0 ? 0 : cosine)) * (180 / constants::pi),
            particle.weight,
            event.kind == ParticleEventKind::Wall ? charge * particle.weight : 0,
        };
    }
    out = event;
    return true;
}

// Advance an existing particle through the step. The sink receives collision
// and impact records in time order and can queue newborns for their remaining
// time. Discard staged records if this function returns false.
template <class Random, class EventSink>
KOKKOS_INLINE_FUNCTION
bool advance_particle_events(
    const FieldGather &fields,
    const ParticleSurfaces &surfaces,
    const ArgonCollisions &gas,
    double start_s,
    double dt_s,
    Random &rng,
    EventSink &&record,
    rf_particle &particle,
    double &depth,
    bool &alive,
    int max_events = 64
) {
    if (!Kokkos::isfinite(dt_s) || dt_s < 0 || !Kokkos::isfinite(start_s) ||
        !Kokkos::isfinite(depth) || depth < 0 || max_events < 1) {
        return false;
    }
    if (!alive || dt_s == 0) return true;
    double elapsed = 0;
    double optical = depth;
    rf_particle working = particle;
    int event_count = 0;
    while (elapsed < dt_s) {
        double interval = dt_s - elapsed;
        ParticleEvent event{};
        while (true) {
            if (!find_particle_event(fields, surfaces, gas, working, start_s + elapsed,
                                     interval, optical, event)) {
                return false;
            }
            if (event.kind != ParticleEventKind::Collision || gas.rate(event.particle) > 0) break;
            // The interpolated rate can cross a cross-section cutoff.
            interval *= 0.5;
            if (elapsed + interval <= elapsed) {
                return false;
            }
        }
        if (event.kind != ParticleEventKind::Flight && ++event_count > max_events) {
            return false;
        }
        if (event.kind == ParticleEventKind::Collision) {
            for (int i = 0; i < 3; ++i)
                event.incident_velocity[i] = event.particle.velocity_m_per_s[i];
                if (!gas.scatter(
                        event.particle, rng, event.collision, event.births, event.birth_count
                    )) {
                return false;
                }
            const double draw = rng.drand();
            event.remaining_depth = -Kokkos::log(draw > 0 ? draw : 0x1p-53);
        }
        if (event.kind != ParticleEventKind::Flight &&
            !record(elapsed + event.elapsed_s, event)) {
            return false;
        }
        working = event.particle;
        optical = event.remaining_depth;
        if (event.kind == ParticleEventKind::Wall || event.kind == ParticleEventKind::Exit) {
            alive = false;
            break;
        }
        const double next = elapsed + event.elapsed_s;
        if (next <= elapsed && event.kind != ParticleEventKind::Collision) {
            return false;
        }
        elapsed = next;
    }
    particle = working;
    depth = optical;
    return true;
}

#endif
