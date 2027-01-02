#ifndef RF_SURFACES_H
#define RF_SURFACES_H

#include "gpu_code/util/mesh_lookup.h"

inline constexpr int particle_exit_tag = -1;

// The first boundary encountered during a particle drift. A fraction greater
// than one means that the drift reached no wall or lower-domain exit.
struct SurfaceHit {
    double fraction = 2.0;
    double nx = 0, ny = 0;
    int tag = particle_exit_tag;
};

class ParticleSurfaces {
public:
    // Build the gas/solid boundary-edge list from the prepared mesh.
    int prepare(const MeshLookup::ExecutionSpace &exec, const SimulationSetup &setup);
    KOKKOS_INLINE_FUNCTION
    bool contains_height(double y) const { return edges_.extent(0) && y >= lower_y_; }

    KOKKOS_INLINE_FUNCTION
    SurfaceHit first_hit(double x, double y, double dx, double dy) const {
        SurfaceHit hit;
        // A lower gas exit competes with the real mesh walls. A solid wall
        // wins a tie with the box exit.
        if (dy < 0 && y >= lower_y_ && y + dy <= lower_y_) {
            hit = {(lower_y_ - y) / dy, 0, 1, particle_exit_tag};
        }
        for (std::size_t i = 0; i < edges_.extent(0); ++i) {
            const auto &edge = edges_(i);
            if (dx * edge.nx + dy * edge.ny >= 0) {
                continue;
            }
            const double det = dx * edge.dy - dy * edge.dx;
            if (det == 0) {
                continue;
            }
            const double ox = edge.x - x, oy = edge.y - y;
            const double t = (ox * edge.dy - oy * edge.dx) / det;
            const double u = (ox * dy - oy * dx) / det;
            if (t >= 0 && t <= 1 && u >= 0 && u <= 1 &&
                (t < hit.fraction || (t == hit.fraction && hit.tag == particle_exit_tag))) {
                hit = {t, edge.nx, edge.ny, edge.tag};
            }
        }
        return hit;
    }

private:
    // A directed mesh edge with an outward normal relative to the gas region.
    struct Edge { double x, y, dx, dy, nx, ny; int tag; };
    Kokkos::View<const Edge *, MeshLookup::MemorySpace> edges_;
    double lower_y_ = 0;
};

#endif
