#include "deposit.h"
#include "constants.h"

int ChargeDepositor::prepare(const ExecutionSpace &exec, const SimulationSetup &setup) {
    // Mesh validation and device lookup construction are shared with field
    // gathering through MeshLookup.
    return lookup_.prepare(exec, setup);
}

int ChargeDepositor::deposit(
    const ExecutionSpace &exec,
    const ParticleView &particles,
    const ChargeView &charge_c,
    const InvalidCountView &invalid_count
) const {
    if (lookup_.node_count() == 0 || charge_c.extent(0) != lookup_.node_count() ||
        !charge_c.data() ||
        !invalid_count.data() || (particles.extent(0) != 0 && !particles.data())) {
        return RF_INVALID_ARGUMENT;
    }

    Kokkos::deep_copy(exec, charge_c, 0.0);
    Kokkos::deep_copy(exec, invalid_count, std::size_t{0});
    const auto lookup = lookup_;
    const double elementary_charge_c = constants::elementary_charge_c;
    using Policy = Kokkos::RangePolicy<ExecutionSpace, Kokkos::IndexType<std::size_t>>;

    // Locate each particle in a candidate triangle and atomically distribute
    // its signed charge to the triangle's three mesh nodes.
    Kokkos::parallel_for(
        "locate and deposit", Policy(exec, 0, particles.extent(0)),
        KOKKOS_LAMBDA(const std::size_t i) {
            const auto &particle = particles(i);
            const double x = particle.position_m[0];
            const double y = particle.position_m[1];
            // Reject invalid species and weights before attempting a mesh
            // lookup or modifying the charge accumulation.
            if (!Kokkos::isfinite(particle.weight) || particle.weight <= 0.0 ||
                (particle.species != RF_ELECTRON && particle.species != RF_ARGON_ION)) {
                Kokkos::atomic_increment(&invalid_count());
                return;
            }

            MeshLookup::Location location{};
            if (!lookup.locate(x, y, location)) {
                Kokkos::atomic_increment(&invalid_count());
                return;
            }
            const double charge = particle.weight * elementary_charge_c;
            const double signed_charge = particle.species == RF_ELECTRON ? -charge : charge;
            for (int j = 0; j < 3; ++j) {
                Kokkos::atomic_add(&charge_c(location.nodes[j]), signed_charge * location.weights[j]);
            }
        });
    return RF_OK;
}
