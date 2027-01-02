#ifndef RF_DEPOSIT_H
#define RF_DEPOSIT_H

#include "gpu_code/util/mesh_lookup.h"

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

    // Expose the prepared lookup to related particle kernels.
    const MeshLookup &lookup() const { return lookup_; }

private:
    MeshLookup lookup_;
};

#endif
