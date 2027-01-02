import unittest
from types import SimpleNamespace

import numpy as np
from dolfinx import fem, mesh
from mpi4py import MPI

from magnetron.constants import VACUUM_PERMITTIVITY
from magnetron.fields.pic_electrostatic import PICElectrostaticSolver
from magnetron.geometry.domain import GasMesh


def parallel_plate_solver(resolution=8, depth=1.0):
    domain = mesh.create_unit_square(MPI.COMM_SELF, resolution, resolution)
    cell_count = domain.topology.index_map(2).size_local
    cells = np.arange(cell_count, dtype=np.int32)
    tags = mesh.meshtags(domain, 2, cells, np.ones(cell_count, dtype=np.int32))
    gas = GasMesh(domain, tags, {"Air": SimpleNamespace(tag=1, dim=2)}, depth)
    space = fem.functionspace(domain, ("Lagrange", 1))
    left = fem.locate_dofs_geometrical(space, lambda x: np.isclose(x[0], 0))
    right = fem.locate_dofs_geometrical(space, lambda x: np.isclose(x[0], 1))
    return PICElectrostaticSolver(gas, {"left": left, "right": right})


class PICFieldTests(unittest.TestCase):
    def test_zero_charge_parallel_plates_produce_linear_potential_and_uniform_field(self):
        solver = parallel_plate_solver()
        load = solver.deposit(np.empty((0, 2)), np.empty(0), np.empty(0))
        coordinates = solver.space.tabulate_dof_coordinates()[:, 0]
        for left_voltage in (-3.0, 2.0):
            with self.subTest(left_voltage=left_voltage):
                result = solver.solve(load, {"left": left_voltage, "right": 0})
                np.testing.assert_allclose(
                    result.potential.x.array, left_voltage * (1 - coordinates), atol=1e-12
                )
                np.testing.assert_allclose(
                    solver.electric_field(result, [0.3, 0.4]), [left_voltage, 0, 0], atol=1e-12
                )
                self.assertAlmostEqual(
                    result.electrode_charge_c["left"], VACUUM_PERMITTIVITY * left_voltage,
                    delta=1e-22,
                )
                self.assertAlmostEqual(
                    result.field_energy_j, 0.5 * VACUUM_PERMITTIVITY * left_voltage**2,
                    delta=1e-22,
                )

    def test_deposition_conserves_charge_and_coincident_pairs_cancel(self):
        solver = parallel_plate_solver()
        position = np.array([[0.3, 0.4]])
        load = solver.deposit(position, np.array([2.0]), np.array([3.0]))
        self.assertAlmostEqual(load.sum(), 6.0, msg="P1 shape values sum to one")
        cancelled = solver.deposit(
            np.repeat(position, 2, axis=0), np.array([-2.0, 2.0]), np.array([3.0, 3.0])
        )
        np.testing.assert_allclose(cancelled, 0, atol=1e-15)

    def test_doubling_depth_halves_space_charge_potential_and_field(self):
        fields = []
        for depth in (1.0, 2.0):
            solver = parallel_plate_solver(depth=depth)
            load = solver.deposit([[0.4, 0.4]], [1e-12], [1])
            result = solver.solve(load, {"left": 0, "right": 0})
            fields.append((result.potential.x.array.copy(), solver.electric_field(result, [0.3, 0.4])))
        np.testing.assert_allclose(fields[0][0], 2 * fields[1][0], rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(fields[0][1], 2 * fields[1][1], rtol=1e-12, atol=1e-14)

    def test_uniform_charge_solution_and_electrode_reactions_match_analytic_result(self):
        solver = parallel_plate_solver(resolution=16)
        density = VACUUM_PERMITTIVITY
        load = np.zeros(solver.space.dofmap.index_map.size_local)
        for cell, volume in solver.gas_mesh.cell_volumes_m3.items():
            np.add.at(load, solver.space.dofmap.cell_dofs(cell), density * volume / 3)
        result = solver.solve(load, {"left": 0, "right": 0})
        coordinates = solver.space.tabulate_dof_coordinates()[:, 0]
        expected = coordinates * (1 - coordinates) / 2
        np.testing.assert_allclose(result.potential.x.array, expected, atol=1e-12)
        for electrode in ("left", "right"):
            self.assertAlmostEqual(
                result.electrode_charge_c[electrode], -density / 2, delta=1e-22,
                msg="Each grounded plate collects half the induced charge",
            )

    def test_uniform_charge_field_converges_with_mesh_refinement(self):
        errors = []
        for resolution in (8, 16):
            solver = parallel_plate_solver(resolution=resolution)
            load = np.zeros(solver.space.dofmap.index_map.size_local)
            for cell, volume in solver.gas_mesh.cell_volumes_m3.items():
                np.add.at(
                    load, solver.space.dofmap.cell_dofs(cell),
                    VACUUM_PERMITTIVITY * volume / 3,
                )
            result = solver.solve(load, {"left": 0, "right": 0})
            x = 0.27
            field = solver.electric_field(result, [x, 0.43])
            # For rho = epsilon and grounded plates, E_x = x - 1/2.
            errors.append(abs(field[0] - (x - 0.5)))
        self.assertLess(errors[1], errors[0], "Field gradient improves on the finer mesh")

    def test_tagged_magnetron_conductors_build_on_the_same_imported_mesh(self):
        import tempfile
        from pathlib import Path
        from dolfinx.io import gmsh as dolfinx_gmsh
        from magnetron.config.loader import load_config
        from magnetron.geometry import MagnetronGeometry, MagnetronMesh

        config = load_config()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "magnetron.msh"
            MagnetronMesh(MagnetronGeometry(config.geometry), config.mesh).generate(path)
            imported = dolfinx_gmsh.read_from_msh(str(path), MPI.COMM_SELF, gdim=2)
            gas = GasMesh(imported.mesh, imported.cell_tags, imported.physical_groups, 0.01)
            solver = PICElectrostaticSolver.from_tagged_conductors(
                gas, imported.cell_tags, imported.physical_groups
            )
            load = solver.deposit(np.empty((0, 2)), np.empty(0), np.empty(0))
            result = solver.solve(load, {"Target": -100, "AnodeLeft": 0, "AnodeRight": 0})
            self.assertIs(solver.domain, gas.domain)
            self.assertAlmostEqual(
                result.electrode_charge_c["Target"]
                + result.electrode_charge_c["AnodeLeft"]
                + result.electrode_charge_c["AnodeRight"], 0, delta=1e-20,
                msg="The total electrode reaction vanishes without deposited charge",
            )

    def test_outside_particles_and_overlapping_electrodes_are_rejected(self):
        solver = parallel_plate_solver()
        with self.assertRaisesRegex(ValueError, "outside the gas"):
            solver.deposit([[2, 2]], [1], [1])
        with self.assertRaisesRegex(ValueError, "overlap"):
            PICElectrostaticSolver(solver.gas_mesh, {"one": [0], "two": [0]})


if __name__ == "__main__":
    unittest.main()