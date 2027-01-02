#ifndef RF_DEPOSIT_H
#define RF_DEPOSIT_H

#include "setup.h"

#include <Kokkos_Core.hpp>

// Build a device-side spatial lookup and deposit live particle charge onto
// mesh nodes using barycentric weights within each gas-region triangle.
class ChargeDepositor {
public:
    using ExecutionSpace = Kokkos::DefaultExecutionSpace;
    using MemorySpace = ExecutionSpace::memory_space;
    using ParticleView = Kokkos::View<const rf_particle *, MemorySpace>;
    using ChargeView = Kokkos::View<double *, MemorySpace>;
    using InvalidCountView = Kokkos::View<std::size_t, MemorySpace>;

    // Build and upload the triangle and spatial-bin lookup once per mesh after
    // Kokkos is initialized. Complete prior users before rebuilding or
    // destroying this depositor.
    int prepare(const ExecutionSpace &exec, const SimulationSetup &setup);

    // Queue a fresh charge load in coulombs, stored in setup.nodes order.
    // Pass only live particles after the caller has applied particle-domain
    // rules. If invalid_count is nonzero after execution, discard the load.
    // Keep all views alive until the queued work completes.
    int deposit(
        const ExecutionSpace &exec,
        const ParticleView &particles,
        const ChargeView &charge_c,
        const InvalidCountView &invalid_count
    ) const;

private:
    // Precomputed data for barycentric coordinates in one triangle.
    struct Triangle {
        std::size_t nodes[3];
        double x0;
        double y0;
        double inverse[4];
    };

    struct Grid {
        double x_min, x_max, y_min, y_max;
        double dx, dy;
        std::size_t side;

        // Map one coordinate to a clamped grid-cell index.
        KOKKOS_INLINE_FUNCTION
        std::size_t cell_index(double position, double lower, double spacing) const {
            const double index = (position - lower) / spacing;
            if (index <= 0.0) {
                return 0;
            }
            if (index >= static_cast<double>(side)) {
                return side - 1;
            }
            return static_cast<std::size_t>(index);
        }

        // Flatten a two-dimensional cell coordinate into the bin array.
        KOKKOS_INLINE_FUNCTION
        std::size_t bin(double x, double y) const {
            return cell_index(y, y_min, dy) * side + cell_index(x, x_min, dx);
        }
    };

    Grid grid_{};
    std::size_t node_count_ = 0;
    Kokkos::View<const Triangle *, MemorySpace> triangles_;
    Kokkos::View<const std::size_t *, MemorySpace> bin_offsets_;
    Kokkos::View<const std::size_t *, MemorySpace> bin_triangles_;
};

#endif
