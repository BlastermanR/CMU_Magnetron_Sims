# RF sputtering simulation

The notebook loads the hardware and simulation configuration and generates a
tagged 2D Gmsh mesh. Run it from this project directory after installing the
package and notebook dependencies:

```bash
python -m pip install -e '.[notebook]'
jupyter notebook notebooks/setup.ipynb
```

Gmsh also requires its system graphics libraries. The generated mesh is
written to `results/magnetron.msh`.

`config/simulation.yaml` sets `particle_region.buffer_below_target_m` (default
3 mm). The particle box extends from that distance below the target's front
face to the top and sides of the full field mesh. The notebook overlays it on
`results/magnetron.svg`; it does not crop or alter the field mesh. Native setup
validates and stores these bounds, available through `Simulation.particle_box()`.
Particle motion and recording exits at the lower edge are future solver work.

Build the shared library with `make` in `../simulation_kernel_2D`.
The native build requires the Gmsh C++ headers and shared library. If Gmsh is
installed in the active Python environment, provide its prefix with
`make CMAKE_ARGS="-DCMAKE_PREFIX_PATH=$CONDA_PREFIX"`.
The build uses an installed Kokkos package when available and otherwise
downloads Kokkos 4.4.01. An installed package can be selected with
`make CMAKE_ARGS="-DCMAKE_PREFIX_PATH=/path/to/kokkos"`. For a source build,
Kokkos backend and architecture options can be passed through `CMAKE_ARGS`.
Use a Kokkos-compatible compiler and a fresh build directory when changing
backends.
The notebook calls its placeholder `simulate()` function. The function
currently prints a message and does not yet consume the configuration or mesh.

The Python `Simulation` class uses the C declarations in
`../simulation_kernel_2D/src/simulation.h`. It creates and closes a native
handle, loads the tagged triangular mesh, and can report its initial progress:

```python
from simulation import Simulation

with Simulation(config, mesh_path) as sim:
    print(sim.progress().duration_s)
```

`advance` will run a batch of timesteps per call. `field`, `particles`,
`read_impacts`, and `diagnostics` will read accepted simulation results.
`save_checkpoint` and `load_checkpoint` will preserve and restore state.
These operations raise `NotImplementedError` until the solver is connected.
