#ifndef RF_SETUP_H
#define RF_SETUP_H

#include "simulation.h"

#include <array>
#include <cstddef>
#include <vector>

struct MeshTriangle {
    std::array<std::size_t, 3> nodes;
    int physical_tag;
};

struct SimulationSetup {
    rf_config config;
    std::vector<std::array<double, 2>> nodes;
    std::vector<MeshTriangle> triangles;
};

SimulationSetup load_setup(const rf_config &config, const char *mesh_path);

#endif
