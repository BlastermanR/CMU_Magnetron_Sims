#include "simulation.h"
#include "setup.h"

#include <cstdio>
#include <memory>
#include <new>

// Opaque handle exposed through the C API. The mesh and configuration remain
// owned by the native simulation for the lifetime of the handle.
struct rf_simulation {
    SimulationSetup setup;
};

extern "C" {

// Keep this value in sync with the ABI expected by the Python wrapper.
uint32_t rf_abi_version(void) {
    return 2;
}

const char *rf_status_message(int status) {
    switch (status) {
    case RF_OK:
        return "Success";
    case RF_INVALID_ARGUMENT:
        return "Invalid simulation argument";
    case RF_NOT_IMPLEMENTED:
        return "The native simulation engine has not been implemented";
    case RF_BUFFER_TOO_SMALL:
        return "The result buffer is too small";
    case RF_INTERNAL_ERROR:
        return "Internal simulation error";
    default:
        return "Unknown simulation status";
    }
}

// Create the handle and publish it only after setup succeeds.
int rf_create(
    const rf_config *config,
    const char *mesh_path,
    rf_simulation **out
) {
    if (!out) {
        return RF_INVALID_ARGUMENT;
    }

    *out = nullptr;
    std::unique_ptr<rf_simulation> simulation(new (std::nothrow) rf_simulation{});
    if (!simulation) {
        return RF_INTERNAL_ERROR;
    }

    const int status = load_setup(config, mesh_path, simulation->setup);
    if (status == RF_OK) {
        *out = simulation.release();
    }
    return status;
}

void rf_destroy(rf_simulation *simulation) {
    delete simulation;
}

// Advance is intentionally a stub until the native solver is implemented.
int rf_advance(rf_simulation *simulation, uint64_t max_steps) {
    if (!simulation) {
        return RF_INVALID_ARGUMENT;
    }
    return max_steps == 0 ? RF_OK : RF_NOT_IMPLEMENTED;
}

// Report the initial state while time advancement is not yet implemented.
int rf_get_progress(const rf_simulation *simulation, rf_progress *out) {
    if (!simulation || !out) {
        return RF_INVALID_ARGUMENT;
    }
    *out = {0, 0.0, simulation->setup.config.duration_s};
    return RF_OK;
}

// Result-producing APIs below currently validate their handles and buffers,
// then report that the corresponding solver feature is not implemented.
int rf_get_diagnostics(const rf_simulation *simulation, rf_diagnostics *out) {
    return simulation && out ? RF_NOT_IMPLEMENTED : RF_INVALID_ARGUMENT;
}

int rf_get_particle_box(const rf_simulation *simulation, rf_particle_box *out) {
    if (!simulation || !out) {
        return RF_INVALID_ARGUMENT;
    }
    const rf_config &config = simulation->setup.config;
    *out = {config.particle_x_min_m, config.particle_x_max_m,
            config.particle_y_min_m, config.particle_y_max_m};
    return RF_OK;
}

int rf_get_field(
    const rf_simulation *simulation,
    int field,
    double *buffer,
    size_t capacity,
    size_t *count
) {
    if (!simulation || !count || (!buffer && capacity) ||
        field < RF_CHARGE_C || field > RF_MAGNETIC_Y_T) {
        return RF_INVALID_ARGUMENT;
    }
    return RF_NOT_IMPLEMENTED;
}

int rf_get_particles(
    const rf_simulation *simulation,
    rf_particle *buffer,
    size_t capacity,
    size_t *count
) {
    return simulation && count && (buffer || capacity == 0)
        ? RF_NOT_IMPLEMENTED : RF_INVALID_ARGUMENT;
}

int rf_read_impacts(
    const rf_simulation *simulation,
    uint64_t,
    rf_impact *buffer,
    size_t capacity,
    size_t *count
) {
    return simulation && count && (buffer || capacity == 0)
        ? RF_NOT_IMPLEMENTED : RF_INVALID_ARGUMENT;
}

// Checkpoint persistence will use the validated path once implemented.
int rf_save_checkpoint(const rf_simulation *simulation, const char *path) {
    return simulation && path && *path ? RF_NOT_IMPLEMENTED : RF_INVALID_ARGUMENT;
}

int rf_load_checkpoint(rf_simulation *simulation, const char *path) {
    return simulation && path && *path ? RF_NOT_IMPLEMENTED : RF_INVALID_ARGUMENT;
}

// Temporary entry point retained for compatibility with existing callers.
void simulate(void) {
    std::puts("simualate");
    std::fflush(stdout);
}

}
