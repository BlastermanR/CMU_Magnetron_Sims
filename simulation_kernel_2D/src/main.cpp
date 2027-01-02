#include "simulation.h"
#include "setup.h"

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>

struct rf_simulation {
    SimulationSetup setup;
};

extern "C" {

uint32_t rf_abi_version(void) {
    return 1;
}

const char *rf_status_message(int status) {
    switch (status) {
    case RF_OK: return "Success";
    case RF_INVALID_ARGUMENT: return "Invalid simulation argument";
    case RF_NOT_IMPLEMENTED: return "The native simulation engine has not been implemented";
    case RF_BUFFER_TOO_SMALL: return "The result buffer is too small";
    case RF_INTERNAL_ERROR: return "Internal simulation error";
    default: return "Unknown simulation status";
    }
}

int rf_create(const rf_config *config, const char *mesh_path, rf_simulation **out) {
    if (!out) {
        return RF_INVALID_ARGUMENT;
    }
    *out = nullptr;
    if (!config || !mesh_path || !*mesh_path ||
        !std::isfinite(config->duration_s) || config->duration_s <= 0 ||
        !std::isfinite(config->time_step_s) || config->time_step_s <= 0) {
        return RF_INVALID_ARGUMENT;
    }
    try {
        *out = new rf_simulation{load_setup(*config, mesh_path)};
    } catch (const std::invalid_argument &) {
        return RF_INVALID_ARGUMENT;
    } catch (...) {
        return RF_INTERNAL_ERROR;
    }
    return RF_OK;
}

void rf_destroy(rf_simulation *simulation) {
    delete simulation;
}

int rf_advance(rf_simulation *simulation, uint64_t max_steps) {
    if (!simulation) {
        return RF_INVALID_ARGUMENT;
    }
    return max_steps == 0 ? RF_OK : RF_NOT_IMPLEMENTED;
}

int rf_get_progress(const rf_simulation *simulation, rf_progress *out) {
    if (!simulation || !out) {
        return RF_INVALID_ARGUMENT;
    }
    *out = {0, 0.0, simulation->setup.config.duration_s};
    return RF_OK;
}

int rf_get_diagnostics(const rf_simulation *simulation, rf_diagnostics *out) {
    return simulation && out ? RF_NOT_IMPLEMENTED : RF_INVALID_ARGUMENT;
}

int rf_get_field(const rf_simulation *simulation, int field, double *buffer,
                 size_t capacity, size_t *count) {
    if (!simulation || !count || (!buffer && capacity) ||
        field < RF_CHARGE_C || field > RF_MAGNETIC_Y_T) {
        return RF_INVALID_ARGUMENT;
    }
    return RF_NOT_IMPLEMENTED;
}

int rf_get_particles(const rf_simulation *simulation, rf_particle *buffer,
                     size_t capacity, size_t *count) {
    return simulation && count && (buffer || capacity == 0)
        ? RF_NOT_IMPLEMENTED : RF_INVALID_ARGUMENT;
}

int rf_read_impacts(const rf_simulation *simulation, uint64_t, rf_impact *buffer,
                    size_t capacity, size_t *count) {
    return simulation && count && (buffer || capacity == 0)
        ? RF_NOT_IMPLEMENTED : RF_INVALID_ARGUMENT;
}

int rf_save_checkpoint(const rf_simulation *simulation, const char *path) {
    return simulation && path && *path ? RF_NOT_IMPLEMENTED : RF_INVALID_ARGUMENT;
}

int rf_load_checkpoint(rf_simulation *simulation, const char *path) {
    return simulation && path && *path ? RF_NOT_IMPLEMENTED : RF_INVALID_ARGUMENT;
}

void simulate(void) {
    std::puts("simualate");
    std::fflush(stdout);
}

}
