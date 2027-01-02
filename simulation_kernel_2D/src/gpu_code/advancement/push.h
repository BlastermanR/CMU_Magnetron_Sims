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

#endif
