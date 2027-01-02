#include "Drive.h"
#include "constants.h"

#include <cmath>

int evaluate_drive(const rf_config &config, double time_s, DriveState &out) {
    // Validate inputs before calculating the phase or modifying the output.
    if (!std::isfinite(time_s) || time_s < 0 ||
        !std::isfinite(config.frequency_hz) || config.frequency_hz <= 0 ||
        !std::isfinite(config.rf_voltage_peak_v) ||
        config.rf_voltage_peak_v < 0 ||
        !std::isfinite(config.initial_bias_voltage) ||
        !std::isfinite(config.ground_voltage_v)) {
        return RF_INVALID_ARGUMENT;
    }

    // Normalize elapsed time to cycles so the phase remains in [0, 1).
    const double cycles = time_s * config.frequency_hz;
    if (!std::isfinite(cycles)) {
        return RF_INVALID_ARGUMENT;
    }

    const double phase = std::fmod(cycles, 1.0);

    // Apply the bias and sinusoidal RF contribution to the target electrode.
    const double target = config.initial_bias_voltage +
                          config.rf_voltage_peak_v * std::sin(constants::two_pi * phase);
    if (!std::isfinite(target)) {
        return RF_INVALID_ARGUMENT;
    }

    out = {phase, target, config.ground_voltage_v};
    return RF_OK;
}
