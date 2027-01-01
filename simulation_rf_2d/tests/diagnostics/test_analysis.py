import unittest

import numpy as np

from magnetron.diagnostics.analysis import electron_eedf, energy_distribution, impact_flux, rf_phase, sheath_edge_from_profile, velocity_moments


class DiagnosticsTests(unittest.TestCase):
    def test_phase_wraps_to_half_open_cycle(self):
        np.testing.assert_allclose(rf_phase([0, 0.25, 1, 1.25], 1), [0, 0.25, 0, 0.25])

    def test_drift_is_excluded_from_random_temperature(self):
        result = velocity_moments([[4, 5, 6], [4, 5, 6]], [2, 3], 1, 5)
        self.assertEqual(result["density_per_m3"], 1)
        self.assertEqual(result["drift_m_per_s"], [4, 5, 6])
        self.assertEqual(result["temperature_ev"], 0)

    def test_energy_distribution_normalizes_with_weight_and_bin_width(self):
        density = energy_distribution([0.5, 2.0], [1, 3], [0, 1, 3])
        np.testing.assert_allclose(density, [0.25, 0.375])
        self.assertAlmostEqual(np.dot(density, np.diff([0, 1, 3])), 1)

    def test_sheath_estimate_reports_threshold_sensitivity_and_missing_data(self):
        distances = [0.0, 1.0, 2.0]
        electrons = [0, 2, 8]
        ions = [10, 10, 10]
        self.assertAlmostEqual(sheath_edge_from_profile(distances, electrons, ions, 0.1), 0.5)
        self.assertAlmostEqual(sheath_edge_from_profile(distances, electrons, ions, 0.5), 1.5)
        self.assertIsNone(sheath_edge_from_profile(distances, electrons, [10, 0, 10], 0.5))

    def test_eedf_filters_cell_and_phase_before_normalization(self):
        samples = [
            {"phase_cycles": 0.1, "electron_energies": [
                {"cell_id": 2, "energy_ev": 0.5, "weight": 1},
                {"cell_id": 3, "energy_ev": 0.5, "weight": 100},
            ]},
            {"phase_cycles": 0.4, "electron_energies": [
                {"cell_id": 2, "energy_ev": 1.5, "weight": 3},
            ]},
            {"phase_cycles": 0.5, "electron_energies": [
                {"cell_id": 2, "energy_ev": 0.5, "weight": 100},
            ]},
        ]
        density = electron_eedf(samples, [0, 1, 2], cell_id=2, phase_start=0, phase_end=0.5)
        np.testing.assert_allclose(density, [0.25, 0.75])

    def test_flux_counts_incident_weight_and_wall_charge_separately(self):
        impacts = [
            {"boundary": {"patch_id": 5}, "species": "argon_ion", "time_s": 1.0,
             "weight": 2, "charge_to_surface_c": 3},
            {"boundary": {"patch_id": 5}, "species": "argon_ion", "time_s": 2.0,
             "weight": 4, "charge_to_surface_c": 5},
        ]
        result = impact_flux(impacts, {"5": 2}, 0, 2)["5"]
        self.assertEqual(result["incident_flux_per_m2_s"], 0.5)
        self.assertEqual(result["wall_charge_c"], 3)
        self.assertEqual(result["events"], 1, "End time is excluded")


if __name__ == "__main__":
    unittest.main()
