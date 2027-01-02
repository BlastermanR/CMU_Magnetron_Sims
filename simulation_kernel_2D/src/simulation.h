#ifndef SIMULATION_KERNEL_2D_H
#define SIMULATION_KERNEL_2D_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#  if defined(SIMULATION_KERNEL_BUILD)
#    define SIMULATION_API __declspec(dllexport)
#  else
#    define SIMULATION_API __declspec(dllimport)
#  endif
#elif defined(__GNUC__) || defined(__clang__)
#  define SIMULATION_API __attribute__((visibility("default")))
#else
#  define SIMULATION_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct rf_simulation rf_simulation;

enum rf_status {
    RF_OK = 0,
    RF_INVALID_ARGUMENT = 1,
    RF_NOT_IMPLEMENTED = 2,
    RF_BUFFER_TOO_SMALL = 3,
    RF_INTERNAL_ERROR = 4
};

/* Q, phi and B are per node. E is per triangle. Each follows the input mesh
 * record order. Results describe the last accepted field step.
 */
enum rf_field {
    RF_CHARGE_C = 0,
    RF_POTENTIAL_V = 1,
    RF_ELECTRIC_X_V_PER_M = 2,
    RF_ELECTRIC_Y_V_PER_M = 3,
    RF_MAGNETIC_X_T = 4,
    RF_MAGNETIC_Y_T = 5
};

enum rf_species {
    RF_ELECTRON = 0,
    RF_ARGON_ION = 1
};

/* The initial configuration uses prescribed voltage and a pure argon bath. */
typedef struct {
    double duration_s;
    double time_step_s;
    double output_interval_s; /* Zero selects the field timestep. */
    double out_of_plane_depth_m;
    double initial_density_per_m3;
    double macro_particle_weight;
    double electron_temperature_ev;
    double ion_temperature_ev;
    double pressure_pa;
    double gas_temperature_k;
    double frequency_hz;
    double rf_voltage_peak_v;
    double initial_bias_voltage;
    double ground_voltage_v;
    double eps_r_air;
    double remanence_t;
    double mu_r_air;
    double mu_r_magnet;
    double mu_r_backing;
    uint64_t launch_seed;
    uint64_t collision_seed;
    double particle_x_min_m;
    double particle_x_max_m;
    double particle_y_min_m;
    double particle_y_max_m;
} rf_config;

typedef struct {
    double x_min_m, x_max_m, y_min_m, y_max_m;
} rf_particle_box;

typedef struct {
    uint64_t completed_steps;
    double time_s;
    double duration_s;
} rf_progress;

typedef struct {
    uint64_t live_particle_count;
    uint64_t collision_count;
    uint64_t impact_count;
    double live_charge_c;
    double charge_residual_c;
    double field_energy_j;
    double particle_kinetic_energy_j;
    double particle_energy_residual_j;
} rf_diagnostics;

typedef struct {
    uint64_t id;
    int32_t species;
    double position_m[2];
    double velocity_m_per_s[3];
    double weight;
} rf_particle;

typedef struct {
    uint64_t particle_id;
    int32_t species;
    int32_t boundary_tag;
    double time_s;
    double position_m[2];
    double energy_ev;
    double incidence_angle_deg;
    double weight;
    double charge_to_surface_c;
} rf_impact;

SIMULATION_API uint32_t rf_abi_version(void);
SIMULATION_API const char *rf_status_message(int status);

/* The handle owns a copy of config and mesh_path. Calls on one handle are serial. */
SIMULATION_API int rf_create(const rf_config *config, const char *mesh_path,
                            rf_simulation **out);
SIMULATION_API void rf_destroy(rf_simulation *simulation);
/* Advance up to max_steps, stopping at the configured duration. */
SIMULATION_API int rf_advance(rf_simulation *simulation, uint64_t max_steps);
SIMULATION_API int rf_get_progress(const rf_simulation *simulation, rf_progress *out);
SIMULATION_API int rf_get_particle_box(const rf_simulation *simulation, rf_particle_box *out);
SIMULATION_API int rf_get_diagnostics(const rf_simulation *simulation, rf_diagnostics *out);

/* Use a null buffer and zero capacity to query the required count.
 * Field and particle reads return RF_BUFFER_TOO_SMALL and the required count
 * when the buffer is too small. Impact reads copy a page starting at offset
 * and use count to report elements written, or available on a size query.
 * Capacity and count are measured in elements, and buffers belong to the caller.
 */
SIMULATION_API int rf_get_field(const rf_simulation *simulation, int field,
                               double *buffer, size_t capacity, size_t *count);
SIMULATION_API int rf_get_particles(const rf_simulation *simulation, rf_particle *buffer,
                                   size_t capacity, size_t *count);
SIMULATION_API int rf_read_impacts(const rf_simulation *simulation, uint64_t offset,
                                  rf_impact *buffer, size_t capacity, size_t *count);
SIMULATION_API int rf_save_checkpoint(const rf_simulation *simulation, const char *path);
SIMULATION_API int rf_load_checkpoint(rf_simulation *simulation, const char *path);

SIMULATION_API void simulate(void);

#ifdef __cplusplus
}
#endif

#endif
