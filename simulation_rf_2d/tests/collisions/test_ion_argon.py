import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from magnetron.collisions.cross_sections import CrossSectionTable
from magnetron.collisions.ion_argon import (
    ARGON_ATOMIC_MASS,
    BOLTZMANN_CONSTANT,
    ELEMENTARY_CHARGE,
    ION_MASS_KG,
    IonArgonData,
    collide_ion,
    ion_argon_rates,
    load_ion_argon_data,
    sample_collision_partner,
)


def constant_cross_sections(elastic=1e-18, exchange=0):
    return IonArgonData(
        CrossSectionTable([0, 1e6], [elastic, elastic]),
        CrossSectionTable([0, 1e6], [exchange, exchange]),
        "Synthetic test fixture", "test", "fixture",
    )


class IonArgonTests(unittest.TestCase):
    def test_load_requires_documented_distinct_center_of_mass_tables(self):
        data = {
            "source": "Synthetic fixture", "version": "test",
            "energy_convention": "center_of_mass_ev",
            "decomposition": "isotropic_plus_backscatter",
            "elastic_isotropic": {"energy_ev": [0.01, 10], "sigma_m2": [1e-18, 2e-18]},
            "charge_exchange": {"energy_ev": [0.01, 10], "sigma_m2": [3e-18, 4e-18]},
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ion.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            loaded = load_ion_argon_data(path)
            self.assertEqual(loaded.source, "Synthetic fixture")
            self.assertEqual(len(loaded.data_sha256), 64)
            self.assertAlmostEqual(loaded.charge_exchange.get(0.01), 3e-18)
            data["decomposition"] = "momentum_transfer_plus_exchange"
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "decomposition"):
                load_ion_argon_data(path)

    def test_cold_neutral_rate_equals_density_cross_section_times_relative_speed(self):
        data = constant_cross_sections(2e-18, 3e-18)
        rates = ion_argon_rates(data, 1e20, 0, [1000, 0, 0])
        np.testing.assert_allclose(rates.rates_per_s, [2e5, 3e5])
        self.assertEqual(rates.outside_coverage, ())

    def test_thermal_rate_at_rest_matches_maxwell_mean_speed(self):
        density, temperature, sigma = 1e20, 300, 1e-18
        data = constant_cross_sections(sigma)
        sample = ion_argon_rates(data, density, temperature, [0, 0, 0], quadrature_order=32)
        mean_speed = np.sqrt(8 * BOLTZMANN_CONSTANT * temperature / (np.pi * ARGON_ATOMIC_MASS))
        self.assertAlmostEqual(sample.total_per_s / (density * sigma * mean_speed), 1, delta=0.002)

    def test_thermal_rates_agree_with_independent_maxwellian_monte_carlo(self):
        data = constant_cross_sections(2e-18, 3e-18)
        temperature = 300
        density = 1e20
        thermal_std = np.sqrt(BOLTZMANN_CONSTANT * temperature / ARGON_ATOMIC_MASS)
        rng = np.random.default_rng(88)
        neutrals = rng.normal(0, thermal_std, (150000, 3))
        for ion_speed in (thermal_std, 10 * thermal_std):
            with self.subTest(ion_speed=ion_speed):
                speeds = np.linalg.norm(neutrals - [ion_speed, 0, 0], axis=1)
                expected = density * np.array([2e-18, 3e-18]) * speeds.mean()
                actual = ion_argon_rates(
                    data, density, temperature, [ion_speed, 0, 0], quadrature_order=32
                )
                np.testing.assert_allclose(
                    actual.rates_per_s, expected, rtol=0.008,
                    err_msg="Quadrature rates match an independent Maxwellian sample",
                )

    def test_collision_conditioned_neutral_velocities_are_speed_weighted(self):
        data = constant_cross_sections()
        rng = np.random.default_rng(47)
        temperature = 300
        velocities = np.array([
            sample_collision_partner(data, temperature, [0, 0, 0], rng)[0]
            for _ in range(4000)
        ])
        thermal_variance = BOLTZMANN_CONSTANT * temperature / ARGON_ATOMIC_MASS
        mean_speed_squared = np.mean(np.sum(velocities**2, axis=1))
        self.assertAlmostEqual(mean_speed_squared / thermal_variance, 4, delta=0.12)

    def test_elastic_collision_conserves_momentum_and_energy(self):
        ion = np.array([1000.0, -200.0, 50.0])
        event = collide_ion(constant_cross_sections(), 300, ion, [0, 0], 1, 2, 8,
                            np.random.default_rng(23))
        before = ION_MASS_KG * ion + ARGON_ATOMIC_MASS * event.neutral_initial_velocity_m_per_s
        after = ION_MASS_KG * event.ion_velocity_m_per_s + ARGON_ATOMIC_MASS * event.neutral_velocity_m_per_s
        np.testing.assert_allclose(after, before, atol=1e-36)
        self.assertAlmostEqual(event.ion_energy_change_ev + event.neutral_energy_change_ev, 0, places=12)
        self.assertEqual(event.kind, "elastic_isotropic")
        self.assertFalse(event.fast_neutral_origin)

    def test_cold_charge_exchange_reverses_relative_velocity_and_records_neutral(self):
        ion = np.array([1000.0, 0, 0])
        event = collide_ion(constant_cross_sections(0, 1e-18), 0, ion, [0.2, 0.3], 2, 7, 11,
                            np.random.default_rng(2))
        np.testing.assert_allclose(event.ion_velocity_m_per_s - event.neutral_velocity_m_per_s,
                                   -ion, atol=1e-12)
        self.assertLess(np.linalg.norm(event.ion_velocity_m_per_s), 0.1)
        self.assertEqual(event.kind, "charge_exchange")
        self.assertTrue(event.fast_neutral_origin)
        self.assertEqual((event.parent_id, event.weight, event.time_s), (11, 7, 2))
        self.assertAlmostEqual(event.ion_energy_change_ev + event.neutral_energy_change_ev, 0, places=12)

    def test_missing_table_coverage_is_flagged_and_not_extrapolated(self):
        table = CrossSectionTable([1, 2], [1e-18, 1e-18])
        data = IonArgonData(table, table, "test", "test", "test")
        sample = ion_argon_rates(data, 1e20, 0, [1, 0, 0])
        self.assertEqual(sample.total_per_s, 0)
        self.assertEqual(sample.outside_coverage, ("elastic_isotropic", "charge_exchange"))
        self.assertIn("zero outside", sample.coverage_policy)


if __name__ == "__main__":
    unittest.main()