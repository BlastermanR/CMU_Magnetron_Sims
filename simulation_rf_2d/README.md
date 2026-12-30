# Magnetron Simulation

## Requirements

- [Miniconda](https://docs.anaconda.com/miniconda/)

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/jakubiee/Magnetron.git
cd Magnetron/simulation
```

### 2. Create the environment

Create the Conda environment and install all required dependencies:

```bash
conda env create -f environment.yml
conda activate magnetron
```

### 3. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open a notebook from the `notebooks/` directory and select the `magnetron` kernel if necessary.

## Usage

Simulation notebooks are located in `notebooks/`. Simulation outputs, including mesh files, field data and plots, are saved in `results/`.

## Configuration

Edit `config/hardware.yaml` for geometry and magnet properties and `config/simulation.yaml`
for operating conditions, mesh and particle settings. Lengths are in metres,
time in seconds, pressure in pascals, temperature in kelvin, voltages in volts,
frequency in hertz, and source energy in electronvolts. The electric section sets
`frequency_hz` to 14 MHz and `rf_voltage_peak_v` to a provisional 100 V peak.
The electric field follows the RF waveform with a configurable fixed bias voltage.
The magnetic field is static and plasma feedback is not implemented. Each notebook loads both files from the RF project's
`config/` directory. `load_config(config_dir)` accepts an alternate directory
containing both files. The shared simulation step and the maximum particle
integration step are independent. Gas species use mole fractions summing to one.
The current collision model supports pure Ar only.

## Unit naming

Use snake_case names with a unit suffix for dimensional settings and public
parameters. Examples include `target_diameter_m`, `initial_bias_voltage`,
`remanence_t`, `pressure_pa`, and `duration_s`. Use `_per_` for ratios such
as `velocity_m_per_s`. Particle energies use `_ev` and source angles
may use `_deg`. Dimensionless settings such as `mu_r_air` and
`mole_fraction` have no unit suffix. YAML keys and Python parameter
attributes use the same names.

## Combined simulation

Run notebooks/run_simulation.ipynb in order. The electric update switch enables the RF waveform. The magnetic field is computed once; enabling magnetic updates or plasma feedback raises an error. Outputs default to results/combined.
