#include "setup.h"

extern "C" {
#include <gmshc.h>
}

#include <algorithm>
#include <cmath>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace {

struct GmshFree {
    void operator()(void *pointer) const {
        gmshFree(pointer);
    }
};

template <typename T>
using GmshBuffer = std::unique_ptr<T, GmshFree>;

struct GmshSession {
    ~GmshSession() {
        int error = 0;
        gmshFinalize(&error);
    }
};

struct GmshElements {
    int *types = nullptr;
    size_t type_count = 0;
    size_t **element_tags = nullptr;
    size_t *element_counts = nullptr;
    size_t element_blocks = 0;
    size_t **node_tags = nullptr;
    size_t *node_counts = nullptr;
    size_t node_blocks = 0;

    ~GmshElements() {
        for (size_t i = 0; i < element_blocks; ++i) {
            gmshFree(element_tags[i]);
        }
        for (size_t i = 0; i < node_blocks; ++i) {
            gmshFree(node_tags[i]);
        }
        gmshFree(types);
        gmshFree(element_tags);
        gmshFree(element_counts);
        gmshFree(node_tags);
        gmshFree(node_counts);
    }
};

bool valid_config(const rf_config &config) {
    const double positive[] = {
        config.duration_s, config.time_step_s, config.out_of_plane_depth_m,
        config.initial_density_per_m3, config.macro_particle_weight,
        config.electron_temperature_ev, config.ion_temperature_ev,
        config.pressure_pa, config.gas_temperature_k, config.frequency_hz,
        config.eps_r_air, config.remanence_t, config.mu_r_air,
        config.mu_r_magnet, config.mu_r_backing,
    };
    for (double value : positive) {
        if (!std::isfinite(value) || value <= 0) {
            return false;
        }
    }
    return std::isfinite(config.output_interval_s) && config.output_interval_s >= 0 &&
           std::isfinite(config.rf_voltage_peak_v) && config.rf_voltage_peak_v >= 0 &&
           std::isfinite(config.initial_bias_voltage) &&
           std::isfinite(config.ground_voltage_v) &&
           std::isfinite(config.particle_x_min_m) &&
           std::isfinite(config.particle_x_max_m) &&
           std::isfinite(config.particle_y_min_m) &&
           std::isfinite(config.particle_y_max_m) &&
           config.particle_x_min_m < config.particle_x_max_m &&
           config.particle_y_min_m < config.particle_y_max_m;
}

int read_nodes(SimulationSetup &setup,
               std::unordered_map<std::size_t, std::size_t> &indices) {
    size_t *raw_tags = nullptr;
    double *raw_coordinates = nullptr;
    double *raw_parametric = nullptr;
    size_t node_count = 0;
    size_t coordinate_count = 0;
    size_t parametric_count = 0;
    int error = 0;

    gmshModelMeshGetNodes(&raw_tags, &node_count, &raw_coordinates, &coordinate_count,
                          &raw_parametric, &parametric_count, -1, -1, 0, 0, &error);
    GmshBuffer<size_t> tags(raw_tags);
    GmshBuffer<double> coordinates(raw_coordinates);
    GmshBuffer<double> parametric(raw_parametric);
    if (error || node_count == 0 || coordinate_count / 3 != node_count ||
        coordinate_count % 3 != 0) {
        return RF_INTERNAL_ERROR;
    }

    setup.nodes.reserve(node_count);
    for (size_t i = 0; i < node_count; ++i) {
        const double x = coordinates.get()[3 * i];
        const double y = coordinates.get()[3 * i + 1];
        if (!std::isfinite(x) || !std::isfinite(y) ||
            !indices.emplace(tags.get()[i], i).second) {
            return RF_INTERNAL_ERROR;
        }
        setup.nodes.push_back({x, y});
    }
    return RF_OK;
}

int read_surface(int entity, int physical_tag, SimulationSetup &setup,
                 const std::unordered_map<std::size_t, std::size_t> &indices) {
    GmshElements elements;
    int error = 0;
    gmshModelMeshGetElements(
        &elements.types, &elements.type_count,
        &elements.element_tags, &elements.element_counts, &elements.element_blocks,
        &elements.node_tags, &elements.node_counts, &elements.node_blocks,
        2, entity, &error
    );
    if (error || elements.type_count != elements.element_blocks ||
        elements.type_count != elements.node_blocks) {
        return RF_INTERNAL_ERROR;
    }

    for (size_t block = 0; block < elements.type_count; ++block) {
        if (elements.types[block] != 2 ||
            elements.node_counts[block] % 3 != 0 ||
            elements.node_counts[block] / 3 != elements.element_counts[block]) {
            return RF_INTERNAL_ERROR;
        }
        for (size_t i = 0; i < elements.node_counts[block]; i += 3) {
            MeshTriangle triangle{};
            triangle.physical_tag = physical_tag;
            for (size_t vertex = 0; vertex < 3; ++vertex) {
                auto node = indices.find(elements.node_tags[block][i + vertex]);
                if (node == indices.end()) {
                    return RF_INTERNAL_ERROR;
                }
                triangle.nodes[vertex] = node->second;
            }
            const auto &a = setup.nodes[triangle.nodes[0]];
            const auto &b = setup.nodes[triangle.nodes[1]];
            const auto &c = setup.nodes[triangle.nodes[2]];
            const double area = (b[0] - a[0]) * (c[1] - a[1]) -
                                (b[1] - a[1]) * (c[0] - a[0]);
            if (!std::isfinite(area) || area == 0) {
                return RF_INTERNAL_ERROR;
            }
            setup.triangles.push_back(triangle);
        }
    }
    return RF_OK;
}

int read_triangles(SimulationSetup &setup,
                   const std::unordered_map<std::size_t, std::size_t> &indices) {
    int *raw_groups = nullptr;
    size_t group_values = 0;
    int error = 0;
    gmshModelGetPhysicalGroups(&raw_groups, &group_values, 2, &error);
    GmshBuffer<int> groups(raw_groups);
    if (error || group_values % 2 != 0) {
        return RF_INTERNAL_ERROR;
    }

    const std::unordered_set<int> required{air_region_tag, 2, 10, 11, 12, 20, 30, 31};
    std::unordered_set<int> found;
    std::unordered_set<int> tagged_entities;
    for (size_t i = 0; i < group_values; i += 2) {
        const int physical_tag = groups.get()[i + 1];
        found.insert(physical_tag);
        int *raw_entities = nullptr;
        size_t entity_count = 0;
        gmshModelGetEntitiesForPhysicalGroup(2, physical_tag, &raw_entities, &entity_count, &error);
        GmshBuffer<int> entities(raw_entities);
        if (error) {
            return RF_INTERNAL_ERROR;
        }
        for (size_t j = 0; j < entity_count; ++j) {
            const int entity = entities.get()[j];
            if (!tagged_entities.insert(entity).second ||
                read_surface(entity, physical_tag, setup, indices) != RF_OK) {
                return RF_INTERNAL_ERROR;
            }
        }
    }

    if (setup.triangles.empty()) {
        return RF_INTERNAL_ERROR;
    }
    for (int tag : required) {
        if (!found.count(tag)) {
            return RF_INTERNAL_ERROR;
        }
    }
    int *raw_surfaces = nullptr;
    size_t surface_values = 0;
    gmshModelGetEntities(&raw_surfaces, &surface_values, 2, &error);
    GmshBuffer<int> surfaces(raw_surfaces);
    if (error || surface_values % 2 != 0) {
        return RF_INTERNAL_ERROR;
    }
    for (size_t i = 0; i < surface_values; i += 2) {
        if (!tagged_entities.count(surfaces.get()[i + 1])) {
            return RF_INTERNAL_ERROR;
        }
    }
    return RF_OK;
}

}  // namespace

int load_setup(const rf_config *config, const char *mesh_path, SimulationSetup &setup) {
    if (!config || !mesh_path || !*mesh_path || !valid_config(*config)) {
        return RF_INVALID_ARGUMENT;
    }

    int error = 0;
    const int initialized = gmshIsInitialized(&error);
    if (error || initialized) {
        return RF_INTERNAL_ERROR;
    }
    gmshInitialize(0, nullptr, 0, 0, &error);
    if (error) {
        return RF_INTERNAL_ERROR;
    }
    GmshSession session;
    gmshOptionSetNumber("General.Terminal", 0, &error);
    if (error) {
        return RF_INTERNAL_ERROR;
    }
    gmshOpen(mesh_path, &error);
    if (error) {
        return RF_INTERNAL_ERROR;
    }

    SimulationSetup prepared{*config, {}, {}};
    std::unordered_map<std::size_t, std::size_t> indices;
    int status = read_nodes(prepared, indices);
    if (status == RF_OK) {
        status = read_triangles(prepared, indices);
    }
    if (status == RF_OK) {
        double min_x = prepared.nodes[0][0];
        double max_x = min_x;
        double min_y = prepared.nodes[0][1];
        double max_y = min_y;
        for (const auto &node : prepared.nodes) {
            min_x = std::min(min_x, node[0]);
            max_x = std::max(max_x, node[0]);
            min_y = std::min(min_y, node[1]);
            max_y = std::max(max_y, node[1]);
        }
        const double tolerance = 1e-12;
        if (config->particle_x_min_m < min_x - tolerance ||
            config->particle_x_max_m > max_x + tolerance ||
            config->particle_y_min_m < min_y - tolerance ||
            config->particle_y_max_m > max_y + tolerance) {
            status = RF_INVALID_ARGUMENT;
        }
    }
    if (status == RF_OK) {
        setup = std::move(prepared);
    }
    return status;
}
