#include "deposit.h"
#include "constants.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace {
// Allow small roundoff errors when particles land on shared triangle edges.
constexpr double shape_tolerance = 64.0 * std::numeric_limits<double>::epsilon();
}  // namespace

int ChargeDepositor::prepare(
    const ExecutionSpace &exec,
    const SimulationSetup &setup
) {
    if (!Kokkos::is_initialized()) {
        return RF_INVALID_ARGUMENT;
    }

    struct Bounds {
        double x_min, x_max, y_min, y_max;
    };
    struct BoundedTriangle {
        Triangle triangle;
        Bounds bounds;
    };

    std::vector<BoundedTriangle> gas;
    const double inf = std::numeric_limits<double>::infinity();
    Grid grid{inf, -inf, inf, -inf, 0.0, 0.0, 0};

    // Extract only gas-region triangles and precompute their barycentric
    // coordinate transforms and axis-aligned bounds.
    for (const auto &cell : setup.triangles) {
        if (cell.physical_tag != air_region_tag) {
            continue;
        }
        for (const std::size_t node : cell.nodes) {
            if (node >= setup.nodes.size() || !std::isfinite(setup.nodes[node][0]) ||
                !std::isfinite(setup.nodes[node][1])) {
                return RF_INVALID_ARGUMENT;
            }
        }
        const auto &a = setup.nodes[cell.nodes[0]];
        const auto &b = setup.nodes[cell.nodes[1]];
        const auto &c = setup.nodes[cell.nodes[2]];
        const double bx = b[0] - a[0];
        const double by = b[1] - a[1];
        const double cx = c[0] - a[0];
        const double cy = c[1] - a[1];
        const double det = bx * cy - by * cx;
        if (!std::isfinite(det) || det == 0.0) {
            return RF_INVALID_ARGUMENT;
        }

        const Triangle triangle{
            {cell.nodes[0], cell.nodes[1], cell.nodes[2]},
            a[0],
            a[1],
            {cy / det, -cx / det, -by / det, bx / det},
        };
        for (const double coefficient : triangle.inverse) {
            if (!std::isfinite(coefficient)) {
                return RF_INVALID_ARGUMENT;
            }
        }
        const Bounds bounds{
            std::min({a[0], b[0], c[0]}),
            std::max({a[0], b[0], c[0]}),
            std::min({a[1], b[1], c[1]}),
            std::max({a[1], b[1], c[1]}),
        };
        grid.x_min = std::min(grid.x_min, bounds.x_min);
        grid.x_max = std::max(grid.x_max, bounds.x_max);
        grid.y_min = std::min(grid.y_min, bounds.y_min);
        grid.y_max = std::max(grid.y_max, bounds.y_max);
        gas.push_back({triangle, bounds});
    }
    if (gas.empty()) {
        return RF_INVALID_ARGUMENT;
    }

    // Aim for about as many square bins as gas triangles. Each triangle is
    // listed in every bin touched by its padded bounding box.
    grid.side = static_cast<std::size_t>(std::sqrt(static_cast<double>(gas.size())));
    const double x_span = grid.x_max - grid.x_min;
    const double y_span = grid.y_max - grid.y_min;
    grid.dx = x_span / static_cast<double>(grid.side);
    grid.dy = y_span / static_cast<double>(grid.side);
    if (!std::isfinite(grid.dx) || !std::isfinite(grid.dy) ||
        grid.dx <= 0.0 || grid.dy <= 0.0) {
        return RF_INVALID_ARGUMENT;
    }

    // A point accepted within the shape tolerance can sit just outside the
    // exact bounding box. Pad the bin coverage by the same spatial scale.
    const double x_pad = 2.0 * shape_tolerance * x_span;
    const double y_pad = 2.0 * shape_tolerance * y_span;
    std::vector<std::vector<std::size_t>> bins(grid.side * grid.side);
    std::size_t entry_count = 0;
    for (std::size_t index = 0; index < gas.size(); ++index) {
        const Bounds &b = gas[index].bounds;
        const auto first_x = grid.cell_index(b.x_min - x_pad, grid.x_min, grid.dx);
        const auto last_x = grid.cell_index(b.x_max + x_pad, grid.x_min, grid.dx);
        const auto first_y = grid.cell_index(b.y_min - y_pad, grid.y_min, grid.dy);
        const auto last_y = grid.cell_index(b.y_max + y_pad, grid.y_min, grid.dy);
        for (std::size_t y = first_y; y <= last_y; ++y) {
            for (std::size_t x = first_x; x <= last_x; ++x) {
                bins[y * grid.side + x].push_back(index);
                ++entry_count;
            }
        }
    }

    // Copy the compact lookup tables to the execution space used by deposits.
    Kokkos::View<Triangle *, MemorySpace> triangles("deposit triangles", gas.size());
    Kokkos::View<std::size_t *, MemorySpace> offsets("deposit bin offsets", bins.size() + 1);
    Kokkos::View<std::size_t *, MemorySpace> candidates("deposit bin triangles", entry_count);
    auto host_triangles = Kokkos::create_mirror_view(triangles);
    auto host_offsets = Kokkos::create_mirror_view(offsets);
    auto host_candidates = Kokkos::create_mirror_view(candidates);
    for (std::size_t i = 0; i < gas.size(); ++i) {
        host_triangles(i) = gas[i].triangle;
    }
    std::size_t offset = 0;
    for (std::size_t bin = 0; bin < bins.size(); ++bin) {
        host_offsets(bin) = offset;
        for (const std::size_t index : bins[bin]) {
            host_candidates(offset++) = index;
        }
    }
    host_offsets(bins.size()) = offset;
    Kokkos::deep_copy(exec, triangles, host_triangles);
    Kokkos::deep_copy(exec, offsets, host_offsets);
    Kokkos::deep_copy(exec, candidates, host_candidates);
    exec.fence("upload deposition lookup");

    grid_ = grid;
    node_count_ = setup.nodes.size();
    triangles_ = triangles;
    bin_offsets_ = offsets;
    bin_triangles_ = candidates;
    return RF_OK;
}

int ChargeDepositor::deposit(
    const ExecutionSpace &exec,
    const ParticleView &particles,
    const ChargeView &charge_c,
    const InvalidCountView &invalid_count
) const {
    if (node_count_ == 0 || charge_c.extent(0) != node_count_ || !charge_c.data() ||
        !invalid_count.data() || (particles.extent(0) != 0 && !particles.data())) {
        return RF_INVALID_ARGUMENT;
    }

    Kokkos::deep_copy(exec, charge_c, 0.0);
    Kokkos::deep_copy(exec, invalid_count, std::size_t{0});
    const auto grid = grid_;
    const auto triangles = triangles_;
    const auto offsets = bin_offsets_;
    const auto candidates = bin_triangles_;
    const double elementary_charge_c = constants::elementary_charge_c;
    const double tolerance = shape_tolerance;
    using Policy = Kokkos::RangePolicy<ExecutionSpace, Kokkos::IndexType<std::size_t>>;

    // Locate each particle in a candidate triangle and atomically distribute
    // its signed charge to the triangle's three mesh nodes.
    Kokkos::parallel_for(
        "locate and deposit", Policy(exec, 0, particles.extent(0)),
        KOKKOS_LAMBDA(const std::size_t i) {
            const auto &particle = particles(i);
            const double x = particle.position_m[0];
            const double y = particle.position_m[1];
            if (!Kokkos::isfinite(x) || !Kokkos::isfinite(y) ||
                x < grid.x_min || x > grid.x_max || y < grid.y_min || y > grid.y_max ||
                !Kokkos::isfinite(particle.weight) || particle.weight <= 0.0 ||
                (particle.species != RF_ELECTRON && particle.species != RF_ARGON_ION)) {
                Kokkos::atomic_increment(&invalid_count());
                return;
            }

            const std::size_t bin = grid.bin(x, y);
            for (std::size_t entry = offsets(bin); entry < offsets(bin + 1); ++entry) {
                const auto &triangle = triangles(candidates(entry));
                const double dx = x - triangle.x0;
                const double dy = y - triangle.y0;
                double b = triangle.inverse[0] * dx + triangle.inverse[1] * dy;
                double c = triangle.inverse[2] * dx + triangle.inverse[3] * dy;
                double a = 1.0 - b - c;
                if (a >= -tolerance && b >= -tolerance && c >= -tolerance) {
                    // Clamp tiny negative weights at an edge before normalizing.
                    a = a < 0.0 ? 0.0 : a;
                    b = b < 0.0 ? 0.0 : b;
                    c = c < 0.0 ? 0.0 : c;
                    const double charge = particle.weight * elementary_charge_c;
                    const double signed_charge = particle.species == RF_ELECTRON ? -charge : charge;
                    const double sum = a + b + c;
                    Kokkos::atomic_add(&charge_c(triangle.nodes[0]), signed_charge * (a / sum));
                    Kokkos::atomic_add(&charge_c(triangle.nodes[1]), signed_charge * (b / sum));
                    Kokkos::atomic_add(&charge_c(triangle.nodes[2]), signed_charge * (c / sum));
                    return;
                }
            }
            Kokkos::atomic_increment(&invalid_count());
        });
    return RF_OK;
}
