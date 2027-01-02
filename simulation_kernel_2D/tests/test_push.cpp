#include "gpu_code/advancement/push.h"
#include "gpu_code/deposition/deposit.h"

#include <cmath>
#include <cstdio>
#include <initializer_list>

namespace {
using Values = Kokkos::View<double *, MeshLookup::MemorySpace>;

Values upload(const char *label, std::initializer_list<double> values) {
    Values device(std::string(label), values.size());
    auto host = Kokkos::create_mirror_view(device);
    std::size_t index = 0;
    for (double value : values) host(index++) = value;
    Kokkos::deep_copy(device, host);
    return device;
}

bool near(double actual, double expected) {
    return std::abs(actual - expected) < 1e-12;
}
}

int main(int argc, char **argv) {
    Kokkos::ScopeGuard kokkos(argc, argv);
    const MeshLookup::ExecutionSpace exec;
    SimulationSetup setup{};
    setup.nodes = {{0, 0}, {1, 0}, {0, 1}, {1, 1}, {2, 0}};
    setup.triangles = {{{1, 4, 3}, 2}, {{0, 1, 2}, air_region_tag}, {{3, 2, 1}, air_region_tag}};
    ChargeDepositor depositor;
    if (depositor.prepare(exec, setup) != RF_OK) return 1;

    // Electric fields have a distinct value in each cell, including the solid.
    // Nodal magnetic values encode Bx = 2x + y and By = 4 - x + 3y.
    const auto ex = upload("Ex", {99, 10, 20});
    const auto ey = upload("Ey", {99, -1, -2});
    const auto bx = upload("Bx", {0, 2, 1, 3, 4});
    const auto by = upload("By", {4, 3, 7, 6, 2});
    FieldGather gather, electrostatic;
    if (gather.bind(depositor.lookup(), bx, ey, bx, by) != RF_INVALID_ARGUMENT ||
        gather.bind(depositor.lookup(), ex, ey, bx, {}) != RF_INVALID_ARGUMENT ||
        gather.bind(depositor.lookup(), ex, ey, bx, by) != RF_OK ||
        electrostatic.bind(depositor.lookup(), ex, ey, {}, {}) != RF_OK) {
        std::fprintf(stderr, "FAIL: field view validation\n");
        return 1;
    }

    Kokkos::View<ParticleFields *, MeshLookup::MemorySpace> fields("samples", 5);
    Kokkos::View<int *, MeshLookup::MemorySpace> valid("sample success", 5);
    Kokkos::parallel_for("gather fields", Kokkos::RangePolicy<MeshLookup::ExecutionSpace>(exec, 0, 5),
        KOKKOS_LAMBDA(int i) {
            ParticleFields sample{{-99, 0, 0}, {0, 0, 0}};
            if (i == 0) {
                valid(i) = gather.at(0.25, 0.25, sample);
            } else if (i == 1) {
                rf_particle particle{};
                particle.position_m[0] = 0.2;
                particle.position_m[1] = 0.4;
                particle.velocity_m_per_s[0] = 1.2;
                valid(i) = gather.at_midpoint(particle, 1.0, sample);
            } else if (i == 2) {
                valid(i) = gather.at(0.5, 0.5, sample);
            } else if (i == 3) {
                valid(i) = gather.at(1.4, 0.2, sample);
            } else {
                valid(i) = electrostatic.at(0.25, 0.25, sample);
            }
            fields(i) = sample;
        });
    exec.fence();
    const auto actual = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, fields);
    const auto success = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, valid);
    const double want[][4] = {{10, -1, 0.75, 4.5}, {20, -2, 2.0, 4.4},
                              {10, -1, 1.5, 5.0}, {-99, 0, 0, 0}, {10, -1, 0, 0}};
    for (int i = 0; i < 5; ++i) {
        const auto &sample = actual(i);
        if (success(i) != (i != 3) || !near(sample.electric_v_per_m[0], want[i][0]) ||
            !near(sample.electric_v_per_m[1], want[i][1]) ||
            !near(sample.magnetic_t[0], want[i][2]) || !near(sample.magnetic_t[1], want[i][3]) ||
            sample.electric_v_per_m[2] != 0 || sample.magnetic_t[2] != 0) {
            std::fprintf(stderr, "FAIL: field sample %d\n", i);
            return 1;
        }
    }

    const auto zero_e = upload("zero electric", {0, 0, 0});
    const auto uniform_e = upload("uniform electric", {0, 2, 2});
    const auto uniform_b = upload("uniform magnetic", {1, 1, 1, 1, 1});
    const auto zero_b = upload("zero magnetic", {0, 0, 0, 0, 0});
    FieldGather electric, magnetic, free_flight;
    if (electric.bind(depositor.lookup(), uniform_e, zero_e, {}, {}) != RF_OK ||
        magnetic.bind(depositor.lookup(), zero_e, zero_e, uniform_b, zero_b) != RF_OK ||
        free_flight.bind(depositor.lookup(), zero_e, zero_e, {}, {}) != RF_OK) return 1;
    Kokkos::View<rf_particle *, MeshLookup::MemorySpace> moved("moved", 6);
    Kokkos::View<int *, MeshLookup::MemorySpace> push_ok("push status", 6);
    Kokkos::parallel_for("Boris tests", Kokkos::RangePolicy<MeshLookup::ExecutionSpace>(exec, 0, 6),
        KOKKOS_LAMBDA(int i) {
            rf_particle particle{};
            particle.id = 7;
            particle.weight = 12;
            particle.position_m[0] = 0.25;
            particle.position_m[1] = 0.25;
            particle.velocity_m_per_s[1] = 0.1;
            if (i == 3) particle.position_m[0] = 1.9;
            rf_particle result = particle;
            const double dt = i == 4 ? 0.0 : (i == 5 ? -1.0 : 0.2);
            const double ratio = i == 2 ? -1.0 : 1.0;
            push_ok(i) = advance_boris(i == 0 ? electric : (i == 1 || i == 2 ? magnetic : free_flight),
                                       particle, ratio, dt, result);
            moved(i) = result;
        });
    exec.fence();
    const auto pushed = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, moved);
    const auto ok = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, push_ok);
    if (!ok(0) || !near(pushed(0).velocity_m_per_s[0], 0.4) ||
        !near(pushed(0).position_m[0], 0.29) ||
        !near(pushed(0).position_m[1], 0.27) || pushed(0).id != 7 || pushed(0).weight != 12 ||
        !ok(1) || !ok(2) || pushed(1).velocity_m_per_s[2] >= 0 ||
        pushed(2).velocity_m_per_s[2] <= 0 ||
        !near(std::hypot(pushed(1).velocity_m_per_s[1], pushed(1).velocity_m_per_s[2]), 0.1) ||
        ok(3) || !near(pushed(3).position_m[0], 1.9) ||
        !ok(4) || !near(pushed(4).position_m[1], 0.25) || ok(5)) {
        std::fprintf(stderr, "FAIL: Boris particle advance\n");
        return 1;
    }
    return 0;
}
