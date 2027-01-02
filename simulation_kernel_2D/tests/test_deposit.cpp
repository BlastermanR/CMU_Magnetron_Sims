#include "gpu_code/deposition/deposit.h"
#include "constants.h"

#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

namespace {
int failures = 0;

void check(bool condition, const char *message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        ++failures;
    }
}

SimulationSetup test_mesh() {
    SimulationSetup setup{};
    setup.nodes = {{-1, -1}, {0, -1}, {-1, 0}, {0, 0}, {1, -1},
                   {1, 0}, {-1, 1}, {0, 1}, {1, 1}};
    constexpr int solid_tag = 2;
    setup.triangles = {{{0, 1, 2}, air_region_tag}, {{3, 1, 2}, air_region_tag},
                       {{1, 4, 3}, air_region_tag}, {{3, 4, 5}, air_region_tag},
                       {{2, 3, 6}, air_region_tag}, {{3, 7, 6}, air_region_tag},
                       {{3, 5, 7}, solid_tag}, {{5, 8, 7}, solid_tag}};
    return setup;
}

rf_particle particle(double x, double y, rf_species species, double weight) {
    rf_particle result{};
    result.position_m[0] = x;
    result.position_m[1] = y;
    result.species = species;
    result.weight = weight;
    return result;
}

void check_load(const ChargeDepositor::ExecutionSpace &exec, const ChargeDepositor &deposit,
                const ChargeDepositor::ChargeView &charge,
                const ChargeDepositor::InvalidCountView &invalid,
                const std::vector<rf_particle> &particles,
                const std::vector<double> &expected_in_e, std::size_t expected_invalid,
                const char *case_name) {
    using MemorySpace = ChargeDepositor::MemorySpace;
    Kokkos::View<rf_particle *, MemorySpace> device_particles("test particles", particles.size());
    auto host_particles = Kokkos::create_mirror_view(device_particles);
    for (std::size_t i = 0; i < particles.size(); ++i) {
        host_particles(i) = particles[i];
    }
    Kokkos::deep_copy(exec, device_particles, host_particles);

    check(deposit.deposit(exec, device_particles, charge, invalid) == RF_OK, case_name);
    auto host_charge = Kokkos::create_mirror(charge);
    auto host_invalid = Kokkos::create_mirror(invalid);
    Kokkos::deep_copy(exec, host_charge, charge);
    Kokkos::deep_copy(exec, host_invalid, invalid);
    exec.fence("read deposition test results");

    check(host_invalid() == expected_invalid, case_name);
    double total_charge_in_e = 0.0;
    double expected_total_in_e = 0.0;
    double sum_absolute_charge_in_e = 0.0;
    for (const auto &p : particles) {
        if (std::isfinite(p.weight)) {
            sum_absolute_charge_in_e += std::abs(p.weight);
        }
    }
    const double tolerance = 1e-12 * (1.0 + sum_absolute_charge_in_e);
    for (std::size_t i = 0; i < expected_in_e.size(); ++i) {
        const double actual = host_charge(i) / constants::elementary_charge_c;
        if (std::abs(actual - expected_in_e[i]) > tolerance || !std::isfinite(actual)) {
            std::fprintf(stderr, "FAIL: %s, node %zu expected %.16g e, got %.16g e\n",
                         case_name, i, expected_in_e[i], actual);
            ++failures;
        }
        total_charge_in_e += actual;
        expected_total_in_e += expected_in_e[i];
    }
    check(std::abs(total_charge_in_e - expected_total_in_e) <= tolerance, case_name);
}
} // namespace

int main(int argc, char **argv) {
    Kokkos::ScopeGuard kokkos(argc, argv);
    const ChargeDepositor::ExecutionSpace exec;
    const SimulationSetup setup = test_mesh();
    ChargeDepositor deposit;
    const ChargeDepositor::ChargeView charge("test nodal load", setup.nodes.size());
    const ChargeDepositor::InvalidCountView invalid("test invalid count");

    check(deposit.deposit(exec, {}, charge, invalid) == RF_INVALID_ARGUMENT, "requires setup");
    if (deposit.prepare(exec, setup) != RF_OK) {
        std::fprintf(stderr, "FAIL: valid mesh setup\n");
        return 1;
    }
    check(deposit.deposit(exec, {}, {}, invalid) == RF_INVALID_ARGUMENT, "wrong load size");
    check(deposit.deposit(exec, {}, charge, {}) == RF_INVALID_ARGUMENT, "missing invalid count");

    auto bad_mesh = setup;
    bad_mesh.triangles.front().nodes[1] = setup.nodes.size();
    check(deposit.prepare(exec, bad_mesh) == RF_INVALID_ARGUMENT, "unknown mesh node");
    bad_mesh.triangles.front().nodes[1] = 0;
    check(deposit.prepare(exec, bad_mesh) == RF_INVALID_ARGUMENT, "degenerate gas triangle");
    check(deposit.prepare(exec, SimulationSetup{}) == RF_INVALID_ARGUMENT, "missing gas triangles");

    const std::vector<double> empty(setup.nodes.size(), 0.0);
    const rf_particle ion = particle(-0.75, -0.75, RF_ARGON_ION, 8);
    const rf_particle electron = particle(-0.75, -0.75, RF_ELECTRON, 8);
    check_load(exec, deposit, charge, invalid, {ion, electron}, empty, 0, "coincident cancellation");
    check_load(exec, deposit, charge, invalid,
               {ion, particle(-0.625, -0.75, RF_ELECTRON, 8)},
               {1, -1, 0, 0, 0, 0, 0, 0, 0}, 0, "separated opposite charges");
    check_load(exec, deposit, charge, invalid,
               {particle(-0.5, -0.5, RF_ARGON_ION, 2),
                particle(0, 0.5, RF_ELECTRON, 4),
                particle(1, -1, RF_ARGON_ION, 3)},
               {0, 1, 1, -2, 3, 0, 0, -2, 0}, 0, "edges and outer vertex");

    // Legacy PICElectrostaticSolver.deposit reference mapped by vertex coordinates.
    check_load(exec, deposit, charge, invalid,
               {particle(-0.91, -0.63, RF_ARGON_ION, 11),
                particle(0.27, -0.89, RF_ELECTRON, 4),
                particle(-0.31, 0.59, RF_ARGON_ION, 17),
                particle(0.83, -0.23, RF_ARGON_ION, 9),
                particle(-0.83, 0.13, RF_ELECTRON, 13)},
               {5.94, -1.49, -5.03, 5.85, 0.99, 5.40, 3.58, 4.76, 0},
               0, "legacy nodal load");

    constexpr std::size_t particle_count = 4096;
    const std::vector<rf_particle> shared_nodes(particle_count, electron);
    check_load(exec, deposit, charge, invalid, shared_nodes,
               {-4.0 * particle_count, -2.0 * particle_count, -2.0 * particle_count,
                0, 0, 0, 0, 0, 0}, 0, "many particles sharing vertices");

    const double nan = std::numeric_limits<double>::quiet_NaN();
    rf_particle unknown_species = ion;
    unknown_species.species = -1;
    check_load(exec, deposit, charge, invalid,
               {ion, particle(2, 0, RF_ARGON_ION, 1),
                particle(0.5, 0.25, RF_ARGON_ION, 1),
                particle(nan, -0.5, RF_ARGON_ION, 1),
                particle(-0.5, -0.5, RF_ARGON_ION, 0),
                particle(-0.5, -0.5, RF_ARGON_ION, nan), unknown_species},
               {4, 2, 2, 0, 0, 0, 0, 0, 0}, 6, "invalid particles reported");
    check_load(exec, deposit, charge, invalid, {}, empty, 0, "empty step clears previous results");

    return failures ? 1 : 0;
}
