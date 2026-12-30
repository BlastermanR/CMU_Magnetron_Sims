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
and source energy in electronvolts. Each notebook loads both files from the RF project's
`config/` directory. `load_config(config_dir)` accepts an alternate directory
containing both files. The shared simulation step and the maximum particle
integration step are independent. Gas species use mole fractions summing to one.
The current collision model supports pure Ar only.
