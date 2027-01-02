#ifndef RF_POISSON_H
#define RF_POISSON_H

#include "Drive.h"
#include "setup.h"

#include <Kokkos_Core.hpp>

// Assemble and solve the nodal electrostatic Poisson system, then compute the
// element-centered electric field from the solved nodal potential.
class PoissonSolver {
public:
    using ExecutionSpace = Kokkos::DefaultExecutionSpace;
    using MemorySpace = ExecutionSpace::memory_space;
    using Vector = Kokkos::View<double *, MemorySpace>;
    using Charge = Kokkos::View<const double *, MemorySpace>;

    // Build the sparse matrix, electrode constraints, and device-side lookup
    // data from the prepared mesh. Kokkos must already be initialized.
    int prepare(const ExecutionSpace &exec, const SimulationSetup &setup);

    // Charge is in coulombs per node; potential is in volts per node; and ex
    // and ey are triangle-centered electric fields in V/m. All arrays follow
    // setup order, must use distinct buffers, and are valid on RF_OK.
    int solve(
        const ExecutionSpace &exec,
        const Charge &charge,
        const DriveState &drive,
        const Vector &potential,
        const Vector &ex,
        const Vector &ey,
        double relative_tolerance = 1e-9,
        int max_iterations = 2000
    );

private:
    // Element gradients used to assemble the finite-element stiffness matrix
    // and to recover the electric field after solving for potential.
    struct Triangle {
        std::size_t nodes[3];
        double gx[3], gy[3];
    };
    enum Boundary { Free, Target, Ground };
    Kokkos::View<const std::size_t *, MemorySpace> offsets_, columns_;
    Kokkos::View<const double *, MemorySpace> values_, inverse_diagonal_;
    Kokkos::View<const Boundary *, MemorySpace> boundary_;
    Kokkos::View<const Triangle *, MemorySpace> triangles_;
    Vector residual_, direction_, product_;
};

#endif
