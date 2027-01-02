#include "surfaces.h"

#include <algorithm>
#include <cmath>
#include <map>

int ParticleSurfaces::prepare(
    const MeshLookup::ExecutionSpace &exec,
    const SimulationSetup &setup
) {
    struct Adjacency {
        unsigned gas_count = 0, total = 0;
        std::size_t inside = 0;
        int solid = particle_exit_tag;
    };
    if (!Kokkos::is_initialized() || !std::isfinite(setup.config.particle_y_min_m)) {
        return RF_INVALID_ARGUMENT;
    }

    // Count how many triangles share each undirected edge. A gas edge with one
    // adjacent gas triangle is a particle-facing boundary.
    std::map<std::pair<std::size_t, std::size_t>, Adjacency> adjacency;
    for (const auto &cell : setup.triangles) {
        for (const auto node : cell.nodes) {
            if (node >= setup.nodes.size()) {
                return RF_INVALID_ARGUMENT;
            }
        }
        for (int i = 0; i < 3; ++i) {
            auto &entry = adjacency[std::minmax(cell.nodes[i], cell.nodes[(i + 1) % 3])];
            if (++entry.total > 2) {
                return RF_INVALID_ARGUMENT;
            }
            if (cell.physical_tag == air_region_tag) {
                ++entry.gas_count;
                entry.inside = cell.nodes[(i + 2) % 3];
            } else {
                entry.solid = cell.physical_tag;
            }
        }
    }

    // Orient each exposed edge so its normal points out of the gas region.
    std::vector<Edge> edges;
    for (const auto &[key, entry] : adjacency) {
        if (entry.gas_count != 1) continue;
        const auto &a = setup.nodes[key.first];
        const auto &b = setup.nodes[key.second];
        const auto &inside = setup.nodes[entry.inside];
        const double dx = b[0] - a[0], dy = b[1] - a[1];
        const double length = std::hypot(dx, dy);
        const double side = dx * (inside[1] - a[1]) - dy * (inside[0] - a[0]);
        if (!(length > 0) || !std::isfinite(length) || !std::isfinite(side) || side == 0) {
            return RF_INVALID_ARGUMENT;
        }
        const double sign = side > 0 ? 1.0 : -1.0;
        edges.push_back({
            a[0], a[1], dx, dy,
            -sign * dy / length, sign * dx / length,
            entry.solid,
        });
    }
    if (edges.empty()) {
        return RF_INVALID_ARGUMENT;
    }

    // Upload the boundary list for device-side segment intersection tests.
    Kokkos::View<Edge *, MeshLookup::MemorySpace> device("gas boundary edges", edges.size());
    auto host = Kokkos::create_mirror_view(device);
    for (std::size_t i = 0; i < edges.size(); ++i) host(i) = edges[i];
    Kokkos::deep_copy(exec, device, host);
    exec.fence("upload gas boundaries");
    edges_ = device;
    lower_y_ = setup.config.particle_y_min_m;
    return RF_OK;
}
