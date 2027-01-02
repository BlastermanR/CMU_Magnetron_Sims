#include "gpu_code/poisson/poisson.h"
#include "constants.h"

#include <cmath>
#include <cstdio>
#include <limits>

namespace {

// Collect all failures so one test run reports every violated expectation.
int failures = 0;

void expect(bool passed, const char *message) {
    if (!passed) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        ++failures;
    }
}

bool near(double actual, double expected) {
    return std::abs(actual - expected) < 1e-8;
}

// Construct a five-column, two-node-high strip. The first column is held at
// the target voltage, the last at ground, and the middle columns are gas.
SimulationSetup strip() {
    SimulationSetup setup{};
    setup.config.eps_r_air = 2.0;
    setup.config.out_of_plane_depth_m = 0.25;
    for (std::size_t x = 0; x < 5; ++x) {
        setup.nodes.push_back({static_cast<double>(x), 0});
        setup.nodes.push_back({static_cast<double>(x), 1});
    }
    for (std::size_t i = 0; i < 4; ++i) {
        const auto a = 2 * i;
        const int tag = i == 0 ? 2 : (i == 3 ? 30 : air_region_tag);
        setup.triangles.push_back({{a, a + 2, a + 1}, tag});
        setup.triangles.push_back({{a + 1, a + 3, a + 2}, tag});
    }
    return setup;
}

// Verify the analytic strip solution, plus the solver's validation and mesh
// connectivity checks.
void test_strip(const PoissonSolver::ExecutionSpace &exec) {
    auto setup = strip();
    PoissonSolver solver;
    const PoissonSolver::Vector charge("charge", 10), potential("potential", 10);
    const PoissonSolver::Vector ex("Ex", 8), ey("Ey", 8);
    const DriveState drive{0, 2, 8};

    // A solve before prepare has no matrix or boundary data to use.
    expect(solver.solve(exec, charge, drive, potential, ex, ey) == RF_INVALID_ARGUMENT,
           "solve requires prepare");
    expect(solver.prepare(exec, setup) == RF_OK, "prepare strip");

    // With a uniform strip, the two center nodes see a horizontal stiffness
    // of epsilon * depth. Test both zero charge and a uniform offset charge.
    for (const double offset : {0.0, 2.0}) {
        auto host_charge = Kokkos::create_mirror_view(charge);
        Kokkos::deep_copy(host_charge, 0.0);
        // Both center vertices see a total horizontal stiffness epsilon * depth.
        for (int i : {4, 5}) {
            host_charge(i) = offset * constants::vacuum_permittivity_f_per_m *
                             setup.config.eps_r_air * setup.config.out_of_plane_depth_m;
        }
        Kokkos::deep_copy(exec, charge, host_charge);
        expect(solver.solve(exec, charge, drive, potential, ex, ey) == RF_OK, "solve strip");
        const auto v = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, potential);
        const auto x = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, ex);
        const auto y = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, ey);
        const double expected_v[] = {2, 2, 5 + offset, 8, 8};
        const double expected_x[] = {0, -3 - offset, -3 + offset, 0};
        for (int i = 0; i < 10; ++i) expect(near(v(i), expected_v[i / 2]), "nodal potential");
        for (int i = 0; i < 8; ++i)
            expect(near(x(i), expected_x[i / 2]) && near(y(i), 0), "triangle electric field");
    }

    // An asymmetric load cannot converge in one iteration; the solver should
    // report the configured iteration limit rather than silently succeeding.
    auto host_charge = Kokkos::create_mirror_view(charge);
    Kokkos::deep_copy(host_charge, 0.0);
    host_charge(4) = 1e-12;
    Kokkos::deep_copy(exec, charge, host_charge);
    expect(solver.solve(exec, charge, drive, potential, ex, ey, 1e-9, 1) == RF_INTERNAL_ERROR,
           "report iteration limit for asymmetric load");

    // Non-finite input charge is rejected before it can contaminate the solve.
    Kokkos::deep_copy(charge, std::numeric_limits<double>::quiet_NaN());
    expect(solver.solve(exec, charge, drive, potential, ex, ey) == RF_INVALID_ARGUMENT,
           "reject invalid charge");

    // A node cannot be assigned conflicting fixed-potential electrode types.
    setup.triangles.push_back({{0, 2, 1}, 31});
    expect(solver.prepare(exec, setup) == RF_INVALID_ARGUMENT, "reject overlapping electrodes");

    // Every connected component must touch a fixed-potential boundary; the
    // isolated triangle below is therefore an invalid mesh for this solver.
    setup = strip();
    setup.nodes.insert(setup.nodes.end(), {{10, 10}, {11, 10}, {10, 11}});
    setup.triangles.push_back({{10, 11, 12}, air_region_tag});
    expect(solver.prepare(exec, setup) == RF_INVALID_ARGUMENT, "reject unanchored component");
}

}

int main(int argc, char **argv) {
    Kokkos::ScopeGuard kokkos(argc, argv);
    const PoissonSolver::ExecutionSpace exec;
    test_strip(exec);
    return failures != 0;
}
