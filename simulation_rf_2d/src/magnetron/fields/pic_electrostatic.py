"""Self-consistent electrostatic field for a serial, linear-triangle PIC mesh."""

from dataclasses import dataclass

import numpy as np
import ufl
from dolfinx import fem
from dolfinx.fem import petsc as fem_petsc
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import splu

from ..constants import VACUUM_PERMITTIVITY


@dataclass(frozen=True)
class PICFieldResult:
    """Field solution and integrated conductor charges for one solve."""

    potential: fem.Function
    field_energy_j: float
    electrode_charge_c: dict[str, float]


class PICElectrostaticSolver:
    """Assemble the Poisson operator once on the shared GasMesh domain.

    electrode_dofs maps electrode names to Dirichlet DOF indices in the
    scalar P1 space. Callers can construct these from tagged conductor cells
    or facets on this same mesh. A solve supplies one voltage per electrode.
    The weak form is depth * integral(epsilon * grad(phi) . grad(v)) = Q(v).
    """

    def __init__(self, gas_mesh, electrode_dofs, relative_permittivity=1.0):
        self.gas_mesh = gas_mesh
        self.domain = gas_mesh.domain

        # The SciPy matrix factorization below uses local DOF indices and does
        # not assemble or solve a distributed system.
        if self.domain.comm.size != 1:
            raise ValueError("PIC electrostatics supports one MPI rank")
        if not np.isfinite(relative_permittivity) or relative_permittivity <= 0:
            raise ValueError("relative_permittivity must be finite and positive")

        # Scalar, first-order Lagrange basis functions represent potential at
        # mesh vertices; electrode DOFs prescribe voltages in this same space.
        self.space = fem.functionspace(self.domain, ("Lagrange", 1))
        size = self.space.dofmap.index_map.size_local
        self.electrode_dofs = {}
        used = set()

        # Normalize each electrode's indices and reject overlaps so every
        # constrained DOF has exactly one prescribed voltage.
        for name, dofs in electrode_dofs.items():
            indices = np.asarray(dofs)
            if not isinstance(name, str) or not name:
                raise ValueError("electrode names must be nonempty strings")
            if indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer):
                raise ValueError(
                    "electrode DOFs must be a one-dimensional integer array"
                )
            indices = np.unique(indices)
            if not len(indices) or np.any(indices < 0) or np.any(indices >= size):
                raise ValueError(f"invalid or empty electrode DOFs for {name}")
            if used.intersection(indices.tolist()):
                raise ValueError("electrode DOF sets must not overlap")
            used.update(indices.tolist())
            self.electrode_dofs[name] = indices

        if not used:
            raise ValueError("at least one Dirichlet electrode is required")

        # Partition electrode voltages from the unknown interior potentials.
        self._fixed = np.array(sorted(used), dtype=np.int32)
        self._free = np.setdiff1d(np.arange(size), self._fixed)

        trial = ufl.TrialFunction(self.space)
        test = ufl.TestFunction(self.space)
        epsilon = VACUUM_PERMITTIVITY * relative_permittivity

        # Depth converts the 2D weak-form integral to the physical 3D volume.
        form = fem.form(
            gas_mesh.depth_m
            * epsilon
            * ufl.inner(ufl.grad(trial), ufl.grad(test))
            * ufl.dx
        )
        matrix = fem_petsc.assemble_matrix(form)
        matrix.assemble()

        # Copy the unconstrained matrix before releasing its PETSc storage.
        indptr, indices, values = matrix.getValuesCSR()
        self._matrix = csr_matrix(
            (values.copy(), indices.copy(), indptr.copy()), shape=matrix.size
        )
        matrix.destroy()

        # Factor the free-node block once and reuse it for each solve.
        self._factor = (
            splu(self._matrix[self._free][:, self._free].tocsc())
            if len(self._free)
            else None
        )
        self._coupling = self._matrix[self._free][:, self._fixed]

    @classmethod
    def from_tagged_conductors(
        cls, gas_mesh, cell_tags, physical_groups, relative_permittivity=1.0
    ):
        """Locate target and anode DOFs from their tagged solid cells."""
        space = fem.functionspace(gas_mesh.domain, ("Lagrange", 1))
        electrodes = {}
        for name in ("Target", "AnodeLeft", "AnodeRight"):
            if name not in physical_groups:
                raise ValueError(f"missing electrode physical group {name}")
            cells = cell_tags.find(physical_groups[name].tag)
            electrodes[name] = fem.locate_dofs_topological(space, 2, cells)

        return cls(gas_mesh, electrodes, relative_permittivity)

    def _particle_shape(self, position):
        """Return cell DOFs and P1 shape values in the containing gas triangle."""
        cell = self.gas_mesh.locate_gas_cell(*position)
        if cell is None:
            raise ValueError(f"particle position {position} is outside the gas")

        geometry_dofs = self.domain.geometry.dofmaps[0][cell]
        vertices = self.domain.geometry.x[geometry_dofs, :2]

        # Map the physical triangle to local barycentric coordinates.
        transform = np.column_stack(
            (vertices[1] - vertices[0], vertices[2] - vertices[0])
        )
        local = np.linalg.solve(transform, position - vertices[0])
        shape = np.array([1 - local.sum(), local[0], local[1]])
        dofs = self.space.dofmap.cell_dofs(cell)
        return dofs, shape, transform

    def deposit(self, positions_m, charges_c, weights):
        """Deposit qW in coulombs onto the unconstrained P1 load vector."""
        positions = np.asarray(positions_m, dtype=float)
        charges = np.asarray(charges_c, dtype=float)
        weights = np.asarray(weights, dtype=float)

        if positions.ndim != 2 or positions.shape[1] != 2:
            raise ValueError("positions_m must have shape (N, 2)")
        if charges.shape != (len(positions),) or weights.shape != charges.shape:
            raise ValueError("charges and weights must have shape (N,)")
        if not all(np.isfinite(array).all() for array in (positions, charges, weights)):
            raise ValueError("particle inputs must be finite")
        if np.any(weights <= 0):
            raise ValueError("particle weights must be positive")

        load = np.zeros(self._matrix.shape[0])
        for position, charge, weight in zip(positions, charges, weights):
            dofs, shape, _ = self._particle_shape(position)
            # Distribute the represented charge using the P1 shape weights.
            np.add.at(load, dofs, charge * weight * shape)

        return load

    def solve(self, deposited_charge_c, electrode_voltages_v):
        """Solve Poisson and return potential, field energy and conductor reactions."""
        load = np.asarray(deposited_charge_c, dtype=float)
        if load.shape != (self._matrix.shape[0],) or not np.isfinite(load).all():
            raise ValueError(
                "deposited charge must be a finite vector matching the function space"
            )
        if set(electrode_voltages_v) != set(self.electrode_dofs):
            raise ValueError("one voltage is required for each electrode")
        if not all(np.isfinite(voltage) for voltage in electrode_voltages_v.values()):
            raise ValueError("electrode voltages must be finite")

        potential = fem.Function(self.space)
        potential.name = "Potential"
        for name, indices in self.electrode_dofs.items():
            potential.x.array[indices] = electrode_voltages_v[name]

        if self._factor is not None:
            # Move the known electrode-voltage contribution to the right-hand side.
            rhs = load[self._free] - self._coupling @ potential.x.array[self._fixed]
            potential.x.array[self._free] = self._factor.solve(rhs)
        potential.x.scatter_forward()
        values = potential.x.array

        # The constrained residual is the charge supplied by each conductor.
        reaction = self._matrix @ values - load
        electrode_charge = {
            name: float(reaction[indices].sum())
            for name, indices in self.electrode_dofs.items()
        }

        # The full stiffness matrix gives the integrated electrostatic field energy.
        energy = float(0.5 * values @ (self._matrix @ values))
        return PICFieldResult(potential, energy, electrode_charge)

    def electric_field(self, result, position_m):
        """Gather E = -grad(phi) at a gas position as (Ex, Ey, Ez) in V/m."""
        if result.potential.function_space is not self.space:
            raise ValueError("field result belongs to a different solver")
        position = np.asarray(position_m, dtype=float)
        if position.shape != (2,) or not np.isfinite(position).all():
            raise ValueError("position_m must be a finite two-dimensional point")

        dofs, _, transform = self._particle_shape(position)
        values = result.potential.x.array[dofs]

        # Convert the local linear potential gradient back to physical coordinates.
        gradient = np.linalg.solve(transform.T, values[1:] - values[0])
        return np.array([-gradient[0], -gradient[1], 0.0])
