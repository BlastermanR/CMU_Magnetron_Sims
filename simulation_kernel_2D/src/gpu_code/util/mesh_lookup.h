#ifndef RF_MESH_LOOKUP_H
#define RF_MESH_LOOKUP_H

#include "setup.h"

#include <Kokkos_Core.hpp>
#include <limits>

// Device-callable spatial index for locating points in gas-region triangles
// and returning their barycentric interpolation weights.
class MeshLookup {
public:
    using ExecutionSpace = Kokkos::DefaultExecutionSpace;
    using MemorySpace = ExecutionSpace::memory_space;

    struct Location {
        std::size_t triangle;
        std::size_t nodes[3];
        double weights[3];
    };

    // Build and upload the lookup tables for the gas-region triangles.
    int prepare(const ExecutionSpace &exec, const SimulationSetup &setup);
    std::size_t node_count() const { return node_count_; }
    std::size_t triangle_count() const { return triangle_count_; }

    // On a shared edge, select the first matching gas triangle in mesh order.
    // On success, out contains the triangle index, node indices, and normalized
    // barycentric weights for interpolating fields at the point.
    KOKKOS_INLINE_FUNCTION
    bool locate(double x, double y, Location &out) const {
        if (!grid_.side || !Kokkos::isfinite(x) || !Kokkos::isfinite(y) ||
            x < grid_.x_min || x > grid_.x_max || y < grid_.y_min || y > grid_.y_max) {
            return false;
        }
        const auto bin = grid_.bin(x, y);
        for (auto entry = bin_offsets_(bin); entry < bin_offsets_(bin + 1); ++entry) {
            const auto &triangle = triangles_(bin_triangles_(entry));
            const double dx = x - triangle.x0;
            const double dy = y - triangle.y0;
            double b = triangle.inverse[0] * dx + triangle.inverse[1] * dy;
            double c = triangle.inverse[2] * dx + triangle.inverse[3] * dy;
            double a = 1.0 - b - c;
            if (a >= -shape_tolerance && b >= -shape_tolerance && c >= -shape_tolerance) {
                a = a < 0 ? 0 : a;
                b = b < 0 ? 0 : b;
                c = c < 0 ? 0 : c;
                const double sum = a + b + c;
                out = {
                    triangle.mesh_index,
                    {triangle.nodes[0], triangle.nodes[1], triangle.nodes[2]},
                    {a / sum, b / sum, c / sum},
                };
                return true;
            }
        }
        return false;
    }

private:
    static constexpr double shape_tolerance = 64.0 * std::numeric_limits<double>::epsilon();
    // Precomputed data for barycentric coordinates in one triangle.
    struct Triangle {
        std::size_t mesh_index;
        std::size_t nodes[3];
        double x0;
        double y0;
        double inverse[4];
    };

    struct Grid {
        double x_min, x_max, y_min, y_max;
        double dx, dy;
        std::size_t side;

        // Map one coordinate to a clamped grid-cell index.
        KOKKOS_INLINE_FUNCTION
        std::size_t cell_index(double position, double lower, double spacing) const {
            const double index = (position - lower) / spacing;
            if (index <= 0.0) {
                return 0;
            }
            if (index >= static_cast<double>(side)) {
                return side - 1;
            }
            return static_cast<std::size_t>(index);
        }

        // Flatten a two-dimensional cell coordinate into the bin array.
        KOKKOS_INLINE_FUNCTION
        std::size_t bin(double x, double y) const {
            return cell_index(y, y_min, dy) * side + cell_index(x, x_min, dx);
        }
    };

    Grid grid_{};
    std::size_t node_count_ = 0;
    std::size_t triangle_count_ = 0;
    Kokkos::View<const Triangle *, MemorySpace> triangles_;
    Kokkos::View<const std::size_t *, MemorySpace> bin_offsets_;
    Kokkos::View<const std::size_t *, MemorySpace> bin_triangles_;
};

#endif
