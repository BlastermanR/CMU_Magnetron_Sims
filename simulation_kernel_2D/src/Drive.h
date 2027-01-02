#ifndef RF_DRIVE_H
#define RF_DRIVE_H

#include "simulation.h"

// Boundary values for the electrostatic solve at a requested simulation time.
struct DriveState {
    double phase_cycles;       // Normalized phase in [0, 1).
    double target_voltage_v;   // Driven electrode voltage in volts.
    double ground_voltage_v;   // Ground boundary voltage in volts.
};

// Evaluate the prescribed sine drive:
//     target = bias + peak * sin(2 * pi * frequency * time).
// This function does not update the mesh or advance simulation time. On error,
// `out` is left unchanged.
int evaluate_drive(const rf_config &config, double time_s, DriveState &out);

#endif
