"""Prescribed sinusoidal RF electrode voltage."""

from math import sin, tau


class RFWaveform:
    """Sinusoidal voltage with a constant bias and peak amplitude."""

    def __init__(self, frequency_hz, peak_voltage, bias_voltage):
        self.frequency_hz = frequency_hz
        self.peak_voltage = peak_voltage
        self.bias_voltage = bias_voltage

    def voltage(self, time_s):
        """Evaluate the voltage at time_s, wrapping phase to one cycle."""
        phase_cycles = (time_s * self.frequency_hz) % 1.0
        return self.bias_voltage + self.peak_voltage * sin(tau * phase_cycles)
