#include "gpu_code/advancement/events.h"

#include <cmath>
#include <cstdio>

namespace {

// Deterministic random source: every stochastic branch receives the same
// midpoint draw so event outcomes are reproducible on every execution space.
struct FixedRandom {
    KOKKOS_INLINE_FUNCTION double drand() { return 0.5; }
};
struct Record {
    ParticleEvent event{};
    int count = 0;
    KOKKOS_INLINE_FUNCTION
    bool operator()(double, const ParticleEvent &value) {
        event = value;
        ++count;
        return true;
    }
};

// Per-particle results copied back from device memory for host assertions.
struct Result {
    Record record;
    rf_particle particle;
    bool ok, alive;
};
}

int main(int argc, char **argv) {
    Kokkos::ScopeGuard kokkos(argc, argv);
    const MeshLookup::ExecutionSpace exec;

    // Build a small gas strip with a solid wall on the right and a lower box
    // exit. The five particles below exercise wall, exit, collision, and
    // zero-depth collision events.
    SimulationSetup setup{};
    setup.config.particle_y_min_m = 0.2;
    setup.nodes = {{0, 0}, {1, 0}, {0, 1}, {1, 1}, {2, 0}};
    setup.triangles = {{{0, 1, 2}, air_region_tag}, {{2, 1, 3}, air_region_tag}, {{1, 4, 3}, 2}};
    MeshLookup lookup;
    ParticleSurfaces walls;
    ArgonCollisions argon, vacuum;
    if (lookup.prepare(exec, setup) != RF_OK || walls.prepare(exec, setup) != RF_OK ||
        argon.prepare(exec, 10, {{RF_ARGON_ION, CollisionKind::ChargeExchange, 0, 0, 2}},
                      {{0, 1}, {100, 1}}) != RF_OK) {
        std::fprintf(stderr, "FAIL: stage 7 setup\n");
        return 1;
    }
    Kokkos::View<double *, MeshLookup::MemorySpace> field("zero field", 3);
    FieldGather gather;
    if (gather.bind(lookup, field, field, {}, {}) != RF_OK) {
        return 1;
    }
    Kokkos::View<Result *, MeshLookup::MemorySpace> results("event results", 5);
    Kokkos::parallel_for(
        "advance test particles",
        Kokkos::RangePolicy<MeshLookup::ExecutionSpace>(exec, 0, 5),
        KOKKOS_LAMBDA(int i) {
            Result result{};
            result.particle.species = RF_ARGON_ION;
            result.particle.weight = 2;
            result.particle.position_m[0] = 0.5;
            result.particle.position_m[1] = 0.5;
            result.particle.velocity_m_per_s[i == 1 ? 1 : 0] = i == 1 ? -1.0 : 1.0;
            result.alive = true;
            double depth = i == 2 ? 0.2 : (i == 4 ? 0.0 : 5.0);
            FixedRandom rng;
            result.ok = advance_particle_events(gather, walls, i < 2 ? vacuum : argon,
                1.0, 0.8, rng, result.record, result.particle, depth, result.alive);
            results(i) = result;
        });
    exec.fence();
    auto actual = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, results);

    // Each case records exactly one terminal event. Case 3 is a wall event
    // reached during the second half drift; case 4 starts at collision depth 0.
    for (int i = 0; i < 5; ++i) {
        if (!actual(i).ok || actual(i).record.count != 1) {
            std::fprintf(stderr, "FAIL: event count or status in case %d\n", i);
            return 1;
        }
    }
    const auto &wall = actual(0).record.event;
    const auto &exit = actual(1).record.event;
    const auto &collision = actual(2).record.event;
    const auto &immediate_collision = actual(4).record.event;
    if (wall.kind != ParticleEventKind::Wall || wall.impact.boundary_tag != 2 ||
        std::abs(wall.impact.time_s - 1.5) > 1e-12 ||
        wall.impact.charge_to_surface_c != 2 * constants::elementary_charge_c ||
        actual(0).alive || exit.kind != ParticleEventKind::Exit || actual(1).alive ||
        std::abs(exit.impact.position_m[1] - 0.2) > 1e-12 || exit.impact.charge_to_surface_c != 0 ||
        collision.kind != ParticleEventKind::Collision || collision.collision != CollisionKind::ChargeExchange ||
        !actual(2).alive || std::abs(actual(2).particle.position_m[0] - 0.52) > 1e-12 ||
        actual(2).particle.velocity_m_per_s[0] != 0 || actual(3).record.event.kind != ParticleEventKind::Wall ||
        immediate_collision.kind != ParticleEventKind::Collision || immediate_collision.elapsed_s != 0 ||
        !actual(4).alive || actual(4).particle.position_m[0] != 0.5) {
        std::fprintf(stderr, "FAIL: wall, box exit, collision, or tie handling\n");
        return 1;
    }

    // The ionization table is intentionally centered on electron lab energy,
    // while the ionization threshold uses center-of-mass energy. This verifies
    // that a below-threshold electron produces no collision and that a valid
    // ionization creates one electron and one argon ion with equal weights.
    ArgonCollisions ionization;
    constexpr double beam_speed = 3e6;
    constexpr double lab_energy = 0.5 * constants::electron_mass_kg * beam_speed * beam_speed /
                                  constants::elementary_charge_c;
    if (ionization.prepare(
            exec,
            1e19,
            {{RF_ELECTRON, CollisionKind::Ionization, 15.76, 0, 2}},
            {{lab_energy - 1e-5, 1e-20}, {lab_energy + 1e-5, 1e-20}}
        ) != RF_OK) {
        return 1;
    }
    Kokkos::View<int, MeshLookup::MemorySpace> products_ok("ionization products");
    Kokkos::parallel_for(
        "test ionization",
        Kokkos::RangePolicy<MeshLookup::ExecutionSpace>(exec, 0, 1),
        KOKKOS_LAMBDA(int) {
            rf_particle electron{}, births[2]{};
            electron.species = RF_ELECTRON;
            electron.weight = 4;
            const bool below_threshold = ionization.rate(electron) == 0;
            electron.velocity_m_per_s[0] = beam_speed;
            FixedRandom rng;
            CollisionKind kind{};
            int count = 0;
            products_ok() =
                below_threshold && ionization.scatter(electron, rng, kind, births, count) &&
                count == 2 && kind == CollisionKind::Ionization &&
                births[0].species == RF_ELECTRON && births[1].species == RF_ARGON_ION &&
                births[0].weight == electron.weight && births[1].weight == electron.weight;
        });
    exec.fence();
    if (!Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, products_ok)()) {
        std::fprintf(stderr, "FAIL: ionization threshold or product weight\n");
        return 1;
    }
    return 0;
}
