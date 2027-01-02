#ifndef RF_COLLISIONS_H
#define RF_COLLISIONS_H

#include "gpu_code/util/mesh_lookup.h"
#include "constants.h"

// Supported projectile-neutral interaction channels.
enum class CollisionKind { Elastic, Excitation, Ionization, ChargeExchange };

// A contiguous slice of the shared cross-section table for one channel.
struct CollisionChannel {
    rf_species species;
    CollisionKind kind;
    double threshold_ev;
    std::size_t first, count;
};

// Legacy tables use projectile lab energy for electrons and relative
// center-of-mass energy for ions. Thresholds always use relative energy.
struct CrossSectionPoint {
    double energy_ev;
    double sigma_m2;
};

KOKKOS_INLINE_FUNCTION
double species_mass_kg(int species) {
    return species == RF_ELECTRON ? constants::electron_mass_kg : constants::argon_ion_mass_kg;
}

class ArgonCollisions {
public:
    // Validate and upload neutral density, channels, and cross-section points.
    int prepare(const MeshLookup::ExecutionSpace &exec, double neutral_density,
                const std::vector<CollisionChannel> &channels,
                const std::vector<CrossSectionPoint> &points);

    KOKKOS_INLINE_FUNCTION
    double rate(const rf_particle &particle) const {
        double total = 0;
        for (std::size_t i = 0; i < channels_.extent(0); ++i)
            total += channel_rate(channels_(i), particle);
        return total;
    }

    // Compute one collision using cold-neutral kinematics. Ionization returns
    // an electron and ion with their parent's statistical weight; the caller
    // assigns their IDs.
    template<class Random>
    KOKKOS_INLINE_FUNCTION
    bool scatter(rf_particle &particle, Random &rng, CollisionKind &kind,
                 rf_particle (&births)[2], int &birth_count) const {
        double draw = rng.drand() * rate(particle);
        for (std::size_t i = 0; i < channels_.extent(0); ++i) {
            const auto &channel = channels_(i);
            const double frequency = channel_rate(channel, particle);
            if (!(frequency > 0)) continue;
            if (draw >= frequency) {
                draw -= frequency;
                continue;
            }
            kind = channel.kind;
            birth_count = 0;
            const double mass = species_mass_kg(particle.species);
            const double neutral_mass = constants::argon_atom_mass_kg;
            const double fraction = mass / (mass + neutral_mass);
            const double speed = speed_of(particle);
            const double available = 0.5 * mass * (1 - fraction) * speed * speed -
                                     channel.threshold_ev * constants::elementary_charge_c;
            const double energy = available > 0 ? available : 0;
            const double z = 2 * rng.drand() - 1;
            const double phi = constants::two_pi * rng.drand();
            const double radial = Kokkos::sqrt(1 - z * z);
            const double direction[] = {radial * Kokkos::cos(phi), radial * Kokkos::sin(phi), z};
            if (kind == CollisionKind::Ionization) {
                births[0] = particle;
                births[1] = particle;
                births[0].species = RF_ELECTRON;
                births[1].species = RF_ARGON_ION;
                birth_count = 2;
            }
            for (int axis = 0; axis < 3; ++axis) {
                const double center = fraction * particle.velocity_m_per_s[axis];
                if (kind == CollisionKind::ChargeExchange) {
                    particle.velocity_m_per_s[axis] = 0;
                } else if (kind == CollisionKind::Ionization) {
                    const double relative = Kokkos::sqrt(energy / mass) * direction[axis];
                    particle.velocity_m_per_s[axis] = center + relative;
                    births[0].velocity_m_per_s[axis] = center - relative;
                    births[1].velocity_m_per_s[axis] = center;
                } else {
                    particle.velocity_m_per_s[axis] = center +
                        Kokkos::sqrt(2 * energy * (1 - fraction) / mass) * direction[axis];
                }
            }
            return true;
        }
        return false;
    }

private:
    KOKKOS_INLINE_FUNCTION
    static double speed_of(const rf_particle &p) {
        const auto &v = p.velocity_m_per_s;
        return Kokkos::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    }

    KOKKOS_INLINE_FUNCTION
    double channel_rate(const CollisionChannel &channel, const rf_particle &particle) const {
        if (channel.species != particle.species) {
            return 0;
        }
        const double speed = speed_of(particle);
        const double mass = species_mass_kg(particle.species);
        const double energy = 0.5 * mass * speed * speed / constants::elementary_charge_c;
        const double relative = energy / (1 + mass / constants::argon_atom_mass_kg);
        const double table_energy = particle.species == RF_ELECTRON ? energy : relative;
        std::size_t lo = channel.first, hi = lo + channel.count - 1;
        if (relative < channel.threshold_ev || table_energy < points_(lo).energy_ev ||
            table_energy > points_(hi).energy_ev) return 0;
        while (hi - lo > 1) {
            const auto mid = lo + (hi - lo) / 2;
            if (table_energy < points_(mid).energy_ev) hi = mid;
            else lo = mid;
        }
        const auto &a = points_(lo);
        const auto &b = points_(hi);
        const double fraction = (table_energy - a.energy_ev) / (b.energy_ev - a.energy_ev);
        return density_ * speed * (a.sigma_m2 + fraction * (b.sigma_m2 - a.sigma_m2));
    }

    double density_ = 0;
    Kokkos::View<const CollisionChannel *, MeshLookup::MemorySpace> channels_;
    Kokkos::View<const CrossSectionPoint *, MeshLookup::MemorySpace> points_;
};

#endif
