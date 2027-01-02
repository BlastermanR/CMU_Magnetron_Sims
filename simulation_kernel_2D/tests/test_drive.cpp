#include "Drive.h"

#include <cmath>
#include <cstdio>
#include <limits>

namespace {

// The test executable uses a small local assertion helper so it can report all
// failures in one run instead of stopping at the first failed check.
int failures = 0;

void check(bool condition, const char *message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        ++failures;
    }
}

// Compare floating-point results with a tolerance appropriate for the simple
// trigonometric values used by this test.
bool near(double actual, double expected, double tolerance = 1e-10) {
    return std::abs(actual - expected) <= tolerance;
}

// Verify one valid drive evaluation: status, normalized phase, target voltage,
// and propagation of the configured ground voltage.
void check_sample(
    const rf_config &config,
    double time_s,
    double phase,
    double voltage
) {
    DriveState state{};
    check(evaluate_drive(config, time_s, state) == RF_OK, "valid drive sample");
    check(near(state.phase_cycles, phase), "phase");
    check(near(state.target_voltage_v, voltage), "target voltage");
    check(near(state.ground_voltage_v, config.ground_voltage_v), "ground voltage");
}

// Invalid input must be rejected without partially overwriting the caller's
// existing output state.
void check_invalid(const rf_config &config, double time_s) {
    DriveState state{0.2, 3.0, 4.0};
    check(evaluate_drive(config, time_s, state) == RF_INVALID_ARGUMENT, "invalid input rejected");
    check(
        state.phase_cycles == 0.2 &&
            state.target_voltage_v == 3.0 &&
            state.ground_voltage_v == 4.0,
        "output unchanged on failure");
}

}  // namespace

int main() {
    // Use a 2 Hz drive with a 100 V peak and -100 V DC bias. These values make
    // the expected quarter-cycle voltages easy to calculate by inspection.
    rf_config config{};
    config.frequency_hz = 2.0;
    config.rf_voltage_peak_v = 100.0;
    config.initial_bias_voltage = -100.0;
    config.ground_voltage_v = 12.0;

    // Check the start, quarter, half, and three-quarter points of one cycle.
    // The final sample confirms that phase wraps after many complete cycles.
    check_sample(config, 0.0, 0.0, -100.0);
    check_sample(config, 0.125, 0.25, 0.0);
    check_sample(config, 0.25, 0.5, -100.0);
    check_sample(config, 0.375, 0.75, -200.0);
    check_sample(config, 0.5, 0.0, -100.0);
    check_sample(config, 500.125, 0.25, 0.0);

    // A zero RF peak should reduce the waveform to a constant DC bias while
    // still reporting the correct phase and ground voltage.
    rf_config dc = config;
    dc.rf_voltage_peak_v = 0.0;
    check_sample(dc, 0.125, 0.25, -100.0);

    // Check rejected times and configuration values: negative, non-finite,
    // zero, and overflowing inputs must all return RF_INVALID_ARGUMENT.
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    check_invalid(config, -1.0);
    check_invalid(config, nan);
    check_invalid(config, inf);
    rf_config bad = config;
    bad.frequency_hz = 0.0;
    check_invalid(bad, 0.0);
    bad.frequency_hz = inf;
    check_invalid(bad, 0.0);
    bad = config;
    bad.rf_voltage_peak_v = -1.0;
    check_invalid(bad, 0.0);
    bad.rf_voltage_peak_v = nan;
    check_invalid(bad, 0.0);

    // Bias and ground voltages must be finite, even though they may be
    // negative. The final cases exercise overflow in phase and target voltage.
    bad = config;
    bad.initial_bias_voltage = nan;
    check_invalid(bad, 0.0);
    bad = config;
    bad.ground_voltage_v = inf;
    check_invalid(bad, 0.0);
    check_invalid(config, std::numeric_limits<double>::max());
    bad = config;
    bad.initial_bias_voltage = std::numeric_limits<double>::max();
    bad.rf_voltage_peak_v = std::numeric_limits<double>::max();
    check_invalid(bad, 0.125);

    return failures ? 1 : 0;
}
