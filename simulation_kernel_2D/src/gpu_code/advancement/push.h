#ifndef RF_PUSH_H
#define RF_PUSH_H

#include "gpu_code/util/mesh_lookup.h"

// Electric and magnetic fields sampled at a particle position.
struct ParticleFields {
    double electric_v_per_m[3];
    double magnetic_t[3];
};

// Device-callable field gather. Bind once per set of field buffers, then
// capture by value in the particle kernel on the same execution instance.
class FieldGather {
public:
    using FieldView = Kokkos::View<const double *, MeshLookup::MemorySpace>;

    // Electric components are per triangle. Magnetic components are per node.
    // Pass two empty magnetic views for an electrostatic-only calculation.
    int bind(
        const MeshLookup &lookup,
        const FieldView &ex,
        const FieldView &ey,
        const FieldView &bx,
        const FieldView &by
    );

    // On failure, out is unchanged. The caller handles wall crossings and exits.
    KOKKOS_INLINE_FUNCTION
    bool at(double x, double y, ParticleFields &out) const {
        MeshLookup::Location location{};
        if (!lookup_.locate(x, y, location)) {
            return false;
        }
        ParticleFields fields{{ex_(location.triangle), ey_(location.triangle), 0}, {0, 0, 0}};
        if (bx_.extent(0)) {
            for (int i = 0; i < 3; ++i) {
                const auto node = location.nodes[i];
                fields.magnetic_t[0] += location.weights[i] * bx_(node);
                fields.magnetic_t[1] += location.weights[i] * by_(node);
            }
        }
        if (!Kokkos::isfinite(fields.electric_v_per_m[0]) ||
            !Kokkos::isfinite(fields.electric_v_per_m[1]) ||
            !Kokkos::isfinite(fields.magnetic_t[0]) || !Kokkos::isfinite(fields.magnetic_t[1])) {
            return false;
        }
        out = fields;
        return true;
    }

    // Gather at the end of the first half drift of the Boris step.
    KOKKOS_INLINE_FUNCTION
    bool at_midpoint(const rf_particle &particle, double dt_s, ParticleFields &out) const {
        if (!Kokkos::isfinite(dt_s) || dt_s < 0) {
            return false;
        }
        return at(particle.position_m[0] + 0.5 * dt_s * particle.velocity_m_per_s[0],
                  particle.position_m[1] + 0.5 * dt_s * particle.velocity_m_per_s[1], out);
    }

private:
    MeshLookup lookup_;
    FieldView ex_, ey_, bx_, by_;
};

// Advance a collision-free segment with synchronized position and velocity.
// The caller handles wall and collision events, and supplies signed q/m in
// C/kg. On failure, including an unlocatable midpoint, the particle is unchanged.
KOKKOS_INLINE_FUNCTION
bool advance_boris(const FieldGather &gather, const rf_particle &particle,
                   double charge_to_mass, double duration_s, rf_particle &out) {
    if (!Kokkos::isfinite(duration_s) || duration_s < 0 ||
        !Kokkos::isfinite(charge_to_mass)) return false;
    for (int i = 0; i < 2; ++i)
        if (!Kokkos::isfinite(particle.position_m[i])) return false;
    for (int i = 0; i < 3; ++i)
        if (!Kokkos::isfinite(particle.velocity_m_per_s[i])) return false;
    if (duration_s == 0) {
        out = particle;
        return true;
    }
    ParticleFields fields{};
    if (!gather.at_midpoint(particle, duration_s, fields)) return false;

    const double half = 0.5 * charge_to_mass * duration_s;
    double minus[3], t[3], prime[3], updated[3];
    for (int i = 0; i < 3; ++i) {
        minus[i] = particle.velocity_m_per_s[i] + half * fields.electric_v_per_m[i];
        t[i] = half * fields.magnetic_t[i];
    }
    prime[0] = minus[0] + minus[1] * t[2] - minus[2] * t[1];
    prime[1] = minus[1] + minus[2] * t[0] - minus[0] * t[2];
    prime[2] = minus[2] + minus[0] * t[1] - minus[1] * t[0];
    const double scale = 2.0 / (1.0 + t[0] * t[0] + t[1] * t[1] + t[2] * t[2]);
    updated[0] = minus[0] + scale * (prime[1] * t[2] - prime[2] * t[1]);
    updated[1] = minus[1] + scale * (prime[2] * t[0] - prime[0] * t[2]);
    updated[2] = minus[2] + scale * (prime[0] * t[1] - prime[1] * t[0]);
    rf_particle result = particle;
    for (int i = 0; i < 3; ++i) {
        result.velocity_m_per_s[i] = updated[i] + half * fields.electric_v_per_m[i];
        if (!Kokkos::isfinite(result.velocity_m_per_s[i])) return false;
    }
    for (int i = 0; i < 2; ++i) {
        result.position_m[i] += 0.5 * duration_s *
            (particle.velocity_m_per_s[i] + result.velocity_m_per_s[i]);
        if (!Kokkos::isfinite(result.position_m[i])) return false;
    }
    out = result;
    return true;
}

#endif
