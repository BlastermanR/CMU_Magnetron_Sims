"""Periodic RF voltage lookup shared by simulation and visualization."""
import numpy as np


class RFWaveform:
    def __init__(self, frequency_hz, peak_voltage, bias_voltage, enabled=True):
        self.frequency_hz = frequency_hz
        self.peak_voltage = peak_voltage
        self.bias_voltage = bias_voltage
        self.enabled = enabled
        self.samples = np.sin(2.0 * np.pi * np.arange(4096) / 4096)

    def voltage(self, time):
        phase = (time * self.frequency_hz % 1.0) * len(self.samples)
        index = int(phase)
        fraction = phase - index
        sine = ((1.0 - fraction) * self.samples[index]
                + fraction * self.samples[(index + 1) % len(self.samples)])
        return self.bias_voltage + (self.peak_voltage * sine if self.enabled else 0.0)
