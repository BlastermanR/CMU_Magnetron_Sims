#include "setup.h"

#include <gmsh.h>

#include <cmath>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace {

void validate_config(const rf_config &c) {
    const double positive[] = {
        c.duration_s, c.time_step_s, c.out_of_plane_depth_m,
        c.initial_density_per_m3, c.macro_particle_weight,
        c.electron_temperature_ev, c.ion_temperature_ev, c.pressure_pa,
        c.gas_temperature_k, c.frequency_hz, c.eps_r_air,
        c.remanence_t, c.mu_r_air, c.mu_r_magnet, c.mu_r_backing
    };
    for (double value : positive) {
        if (!std::isfinite(value) || value <= 0) {
            throw std::invalid_argument("Configuration requires positive finite values");
        }
    }
    if (!std::isfinite(c.output_interval_s) || c.output_interval_s < 0 ||
        !std::isfinite(c.rf_voltage_peak_v) || c.rf_voltage_peak_v < 0 ||
        !std::isfinite(c.initial_bias_voltage) || !std::isfinite(c.ground_voltage_v)) {
        throw std::invalid_argument("Invalid voltage or output interval");
    }
}

}

SimulationSetup load_setup(const rf_config &config, const char *mesh_path) {
    validate_config(config);
    if (gmsh::isInitialized()) {
        throw std::runtime_error("Gmsh is already initialized");
    }
    gmsh::initialize();
    try {
        gmsh::option::setNumber("General.Terminal", 0);
        gmsh::open(mesh_path);
        SimulationSetup setup{config, {}, {}};
        std::vector<std::size_t> tags;
        std::vector<double> coordinates, parametric;
        gmsh::model::mesh::getNodes(tags, coordinates, parametric);
        std::unordered_map<std::size_t, std::size_t> indices;
        for (std::size_t i = 0; i < tags.size(); ++i) {
            if (!indices.emplace(tags[i], i).second ||
                !std::isfinite(coordinates[3 * i]) ||
                !std::isfinite(coordinates[3 * i + 1])) {
                throw std::runtime_error("Invalid mesh nodes");
            }
            setup.nodes.push_back({coordinates[3 * i], coordinates[3 * i + 1]});
        }
        gmsh::vectorpair groups;
        gmsh::model::getPhysicalGroups(groups, 2);
        const std::unordered_set<int> required{1, 2, 10, 11, 12, 20, 30, 31};
        std::unordered_set<int> found;
        std::unordered_set<int> tagged_entities;
        for (const auto &group : groups) {
            found.insert(group.second);
            std::vector<int> entities;
            gmsh::model::getEntitiesForPhysicalGroup(2, group.second, entities);
            for (int entity : entities) {
                if (!tagged_entities.insert(entity).second) {
                    throw std::runtime_error("A surface belongs to multiple physical groups");
                }
                std::vector<int> types;
                std::vector<std::vector<std::size_t>> elements, nodes;
                gmsh::model::mesh::getElements(types, elements, nodes, 2, entity);
                for (std::size_t block = 0; block < types.size(); ++block) {
                    if (types[block] != 2) {
                        throw std::runtime_error("Mesh must contain linear triangles");
                    }
                    if (nodes[block].size() != 3 * elements[block].size()) {
                        throw std::runtime_error("Invalid triangle connectivity");
                    }
                    for (std::size_t i = 0; i < nodes[block].size(); i += 3) {
                        MeshTriangle triangle{{
                            indices.at(nodes[block][i]), indices.at(nodes[block][i + 1]),
                            indices.at(nodes[block][i + 2])}, group.second};
                        const auto &a = setup.nodes[triangle.nodes[0]];
                        const auto &b = setup.nodes[triangle.nodes[1]];
                        const auto &c = setup.nodes[triangle.nodes[2]];
                        const double area = (b[0] - a[0]) * (c[1] - a[1]) -
                                            (b[1] - a[1]) * (c[0] - a[0]);
                        if (!std::isfinite(area) || area == 0) {
                            throw std::runtime_error("Degenerate mesh triangle");
                        }
                        setup.triangles.push_back(triangle);
                    }
                }
            }
        }
        if (setup.nodes.empty() || setup.triangles.empty()) {
            throw std::runtime_error("Mesh has no tagged triangles");
        }
        for (int tag : required) {
            if (!found.count(tag)) {
                throw std::runtime_error("Missing required physical group");
            }
        }
        gmsh::vectorpair surfaces;
        gmsh::model::getEntities(surfaces, 2);
        for (const auto &surface : surfaces) {
            if (!tagged_entities.count(surface.second)) {
                throw std::runtime_error("Mesh has an untagged surface");
            }
        }
        gmsh::finalize();
        return setup;
    } catch (...) {
        gmsh::finalize();
        throw;
    }
}
