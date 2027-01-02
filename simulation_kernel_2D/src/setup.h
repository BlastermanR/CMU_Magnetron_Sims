#ifndef RF_SETUP_H
#define RF_SETUP_H

#include "simulation.h"

#include <array>
#include <cstddef>
#include <vector>

inline constexpr int air_region_tag = 1;

// A linear triangular element and the physical group assigned to its surface.
struct MeshTriangle {
    std::array<std::size_t, 3> nodes;
    int physical_tag;
};

// Mesh data prepared for the native simulation.
struct SimulationSetup {
    rf_config config;
    std::vector<std::array<double, 2>> nodes;
    std::vector<MeshTriangle> triangles;
};

// Prepare a complete setup and report its status without exposing exceptions.
int load_setup(const rf_config *config, const char *mesh_path, SimulationSetup &setup);

#endif
