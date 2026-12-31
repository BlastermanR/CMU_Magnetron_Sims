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
The magnetic field is static. PIC configuration is available for the planned plasma feedback solver. Each notebook loads both files from the RF project's
`config/` directory. `load_config(config_dir)` accepts an alternate directory
containing both files. The shared simulation step and the maximum particle
integration step are independent. The source launches electrons at staggered times
throughout `simulation.duration_s`. The `electrons.max_live_electrons` setting
(default 1000) caps the combined live primary and secondary population. The source
fills available slots across each shared step, with slots freed by losses available
in the next step. For matched bias runs, set `electrons.fixed_primary_count`
(current default 1000). Births are evenly spaced across the duration, and the
launch seed controls the initial states. Keep the duration, RF frequency, mesh,
and source settings fixed to match birth phases and initial states. Set the count
to `null` for the refill source. Fixed mode reserves capacity for all remaining
primary launches, which can limit how many secondaries are tracked. Gas species use mole fractions summing to one.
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

Run notebooks/run_simulation.ipynb in order. The electric update switch enables the RF waveform. The magnetic field is computed once. Magnetic updates are not implemented. Outputs default to results/combined.


## PIC configuration

The checked-in settings select the reference simulation. Copy both YAML files to
a separate configuration directory, set `field_updates.plasma_feedback` to
`true`, and add this block to `simulation.yaml`. These values illustrate the
schema and are not validated operating conditions.

```yaml
pic:
  time_step_s: 1.0e-11
  out_of_plane_depth_m: 0.01
  initial_density_per_m3: 1.0e15
  macro_particle_weight: 1.0e5
  electron_temperature_ev: 2.0
  ion_temperature_ev: 0.026
  drive_mode: prescribed
  output_interval_s: 1.0e-9
```

The temperatures specify k_B T in eV for isotropic three-dimensional
Maxwellian velocity distributions with zero mean drift. The macro-particle
weight is the number of real particles represented by each particle. Output
interval is optional and controls recording only. The existing launch and
collision seeds supply the random streams. The existing RF voltage, gas and
duration settings apply. The PIC timestep is independent of the reference
source scheduling and maximum integration steps.

`load_config` validates these settings. The particle runner raises
`NotImplementedError` when plasma feedback is enabled until the PIC solver is
implemented. Circuit drive is not yet available.

## Gas mesh boundaries

For PIC setup, construct `GasMesh(mesh_data.mesh, mesh_data.cell_tags,
mesh_data.physical_groups, depth_m)` using the same imported DOLFINx mesh
as the field solver. `locate_gas_cell(x, y)` returns a mesh cell ID or
`None`. `cell_volumes_m3` maps gas cell IDs to triangle area times
depth. `boundaries` contains gas-facing facets with physical region
names, facet patch IDs, gas-facing normals and facet area times depth.
Facet IDs are stable for a given imported mesh, not across remeshing.

`first_crossing(start, end)` accepts two-dimensional positions in metres
and returns the first outward impact, including its segment fraction, position
and boundary. Its input path is expected to start in the gas or on its boundary.
Surface-born motion directed into the gas and grazing motion do not produce an
immediate impact. Equal-time vertex hits use the smallest facet ID. Target and
anode facets carry target-voltage and ground labels, while outer-domain facets
are numerical exits. Other solid interfaces retain the reference electrostatic
material-interface treatment and absorb particles by default.

The adapter supports linear triangular meshes on one MPI rank and currently
checks crossings against every gas-facing facet. The PIC runner will need to
use these boundary results when it is implemented.

## PIC electrostatic solver

`PICElectrostaticSolver.from_tagged_conductors(gas_mesh, cell_tags,
physical_groups)` uses the shared mesh, target and anode tags. Call
`deposit(positions_m, charges_c, weights)` to form a charge load, then
`solve(load, electrode_voltages_v)` with voltages for Target, AnodeLeft
and AnodeRight. The result contains a DOLFINx potential, electric field
energy and constrained electrode reaction charges. `electric_field(result,
position_m)` gathers the P1 field gradient in the containing gas cell.
The load and electrode reactions are in coulombs and include the configured
out-of-plane depth.

The operator and free-node factorization are built once per solver instance.
The solver currently supports one MPI rank and is ready for integration with
the PIC runner.

## PIC electron–argon collisions

The PIC collision kernel in `collisions/electron_argon.py` samples rates
using the bundled LXCat Biagi-v7.1 dataset retrieved on 25 November 2026.
Its SHA-256 is
`72b36e0cefd8155498bd8ab696b61b9c76e2dcd06d87d08f5b7531664a2`.
The file contains an elastic momentum-transfer table, three excitation
channels with thresholds of 11.55, 13 and 14 eV, and one ionization channel
with a 15.7 eV threshold. Table energies are in eV and cross sections in m².
Interpolation is linear. Each active channel returns zero outside its own
tabulated range, and rate samples report the affected channels. The elastic,
excitation and ionization tables extend to approximately 965, 977–979 and
981 eV respectively.

Neutral argon is stationary in this electron collision model. Scattering is
isotropic in the center-of-mass frame, with the elastic momentum-transfer
cross section used as the isotropic total cross section. Ionization shares
available center-of-mass energy equally between oppositely directed electrons.
The ion carries the center-of-mass velocity. Elastic and excitation events
record neutral recoil energy. These angular and energy-sharing choices are
model assumptions for subsequent validation.

The PIC runner will evaluate rates during each field step, retain remaining
optical depth across steps, record out-of-range samples even when no event
occurs, and insert the paired ionization products. The collision kernel is
available for that integration.

## PIC argon-ion collisions

`collisions/ion_argon.py` models isotropic Ar⁺–Ar scattering and
the backscatter component used for resonant charge exchange. It expects two
consistent, non-overlapping integral cross-section tables. The project currently
has no Ar⁺–Ar dataset. Supply one before using the ion kernel in a physical
run. Phelps discusses this decomposition and the relationship to
momentum-transfer cross sections. [Phelps (1994)](https://doi.org/10.1063/1.357820)

Prepare a UTF-8 JSON file using the structure below. The empty arrays are
placeholders and the loader rejects them. Enter the verified data, source
citation and dataset version. Energies must be center-of-mass energies in eV
and cross sections must be in m².

```json
{
  "source": "Dataset citation and retrieval information",
  "version": "Dataset version",
  "energy_convention": "center_of_mass_ev",
  "decomposition": "isotropic_plus_backscatter",
  "elastic_isotropic": {"energy_ev": [], "sigma_m2": []},
  "charge_exchange": {"energy_ev": [], "sigma_m2": []}
}
```

`load_ion_argon_data(path)` validates the tables and records the file
SHA-256. The loader checks the declared decomposition; the data provider
must establish that the two tables do not overlap. A total momentum-transfer
table and a separate charge-exchange table do not satisfy that contract.
Cross sections are linearly interpolated and set to zero outside each table.
Rate evaluations report out-of-range quadrature nodes. Maxwellian tails are
unbounded, so convergence with table coverage and quadrature order is required.

`ion_argon_rates` integrates the neutral Maxwellian with Gauss–Hermite
quadrature. `collide_ion` samples the collision-conditioned neutral
velocity, then returns the outgoing ion and neutral velocities, energy
changes, weight, time, location and parent ID. A charge-exchange neutral is
marked as an origin for later transport. Synthetic-data tests check the
kernel; production-rate validation still needs the physical dataset.