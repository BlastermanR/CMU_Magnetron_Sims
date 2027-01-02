#include "collisions.h"

#include <cmath>

int ArgonCollisions::prepare(
    const MeshLookup::ExecutionSpace &exec,
    double neutral_density,
    const std::vector<CollisionChannel> &channels,
    const std::vector<CrossSectionPoint> &points
) {
    if (!Kokkos::is_initialized() || !std::isfinite(neutral_density) || neutral_density < 0) {
        return RF_INVALID_ARGUMENT;
    }

    // Validate each channel's table slice, species/kind pairing, thresholds,
    // and strictly increasing cross-section energies.
    for (const auto &channel : channels) {
        if (channel.first > points.size() || channel.count < 2 ||
            channel.count > points.size() - channel.first || channel.threshold_ev < 0 ||
            !std::isfinite(channel.threshold_ev) ||
            (channel.species != RF_ELECTRON && channel.species != RF_ARGON_ION) ||
            (channel.species == RF_ELECTRON && channel.kind == CollisionKind::ChargeExchange) ||
             (channel.species == RF_ARGON_ION && channel.kind != CollisionKind::Elastic &&
              channel.kind != CollisionKind::ChargeExchange)) {
            return RF_INVALID_ARGUMENT;
        }
        for (std::size_t i = channel.first; i < channel.first + channel.count; ++i) {
            const auto &point = points[i];
            if (!std::isfinite(point.energy_ev) || !std::isfinite(point.sigma_m2) ||
                point.energy_ev < 0 || point.sigma_m2 < 0 ||
                (i > channel.first && point.energy_ev <= points[i - 1].energy_ev))
                return RF_INVALID_ARGUMENT;
        }
    }
    Kokkos::View<CollisionChannel *, MeshLookup::MemorySpace> device_channels(
        "collision channels", channels.size()
    );
    Kokkos::View<CrossSectionPoint *, MeshLookup::MemorySpace> device_points(
        "collision cross sections", points.size()
    );
    auto host_channels = Kokkos::create_mirror_view(device_channels);
    auto host_points = Kokkos::create_mirror_view(device_points);
    for (std::size_t i = 0; i < channels.size(); ++i) {
        host_channels(i) = channels[i];
    }
    for (std::size_t i = 0; i < points.size(); ++i) {
        host_points(i) = points[i];
    }
    Kokkos::deep_copy(exec, device_channels, host_channels);
    Kokkos::deep_copy(exec, device_points, host_points);
    exec.fence("upload argon cross sections");
    density_ = neutral_density;
    channels_ = device_channels;
    points_ = device_points;
    return RF_OK;
}
