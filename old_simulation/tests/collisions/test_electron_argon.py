import unittest

import numpy as np

from magnetron.collisions.cross_sections import (
    ArgonCollisionData, CrossSectionTable, ExcitationChannel,
)
from magnetron.collisions.electron_argon import (
    advance_optical_depth, bundled_argon_provenance, collide_electron,
    electron_argon_rates,
)
from magnetron.collisions.gas import ArgonGas
from magnetron.collisions.lxcat import make_argon_collision_data
from magnetron.constants import ARGON_ATOMIC_MASS, ELECTRON_MASS, ELEMENTARY_CHARGE


def velocity_at_energy(energy_ev):
    return np.array([np.sqrt(2 * energy_ev * ELEMENTARY_CHARGE / ELECTRON_MASS), 0, 0])


def synthetic_data():
    table = CrossSectionTable([0, 100], [1e-20, 1e-20])
    return ArgonCollisionData(
        table, [ExcitationChannel("excitation", 10, table)], table, 15
    )


class SelectedChannelRNG:
    def __init__(self, channel):
        self.channel = channel
        self.random = np.random.default_rng(7)

    def choice(self, count, p):
        if p[self.channel] <= 0:
            raise AssertionError("Selected channel must have positive probability")
        return self.channel

    def uniform(self, low, high):
        return self.random.uniform(low, high)


class ElectronArgonTests(unittest.TestCase):
    def test_bundled_file_identity_thresholds_and_pressure_density(self):
        data = make_argon_collision_data()
        provenance = bundled_argon_provenance()
        self.assertEqual(provenance["sha256"], "72b36e0cefd8155498bd8ab696b61b9c76e2dcd06d87d08e8ee08fdc48e29ae6")
        self.assertTrue(data.excitations, "The bundled dataset includes excitation channels")
        self.assertGreater(data.ionization_threshold_ev, 15)
        self.assertLess(data.ionization_threshold_ev, 16)
        self.assertAlmostEqual(ArgonGas(0.2, 300).number_density() / 1e19, 4.8286, places=3)

    def test_rates_use_linear_interpolation_and_zero_outside_each_table(self):
        table = CrossSectionTable([1, 3], [2e-20, 6e-20])
        self.assertAlmostEqual(table.get(2), 4e-20, delta=1e-34)
        self.assertEqual(table.get(0.5), 0)
        self.assertEqual(table.get(4), 0)

    def test_below_threshold_and_out_of_range_channels_are_reported(self):
        data = synthetic_data()
        rates = electron_argon_rates(data, 1e20, velocity_at_energy(9))
        np.testing.assert_array_equal(rates.rates_per_s[1:], [0, 0])
        outside = electron_argon_rates(data, 1e20, velocity_at_energy(101))
        self.assertEqual(outside.total_per_s, 0)
        self.assertEqual(outside.outside_coverage, ("elastic", "excitation", "ionization"))
        self.assertIn("zero", outside.out_of_range_policy)

    def test_optical_depth_sampling_is_exponential_and_independent_of_step_splits(self):
        rng = np.random.default_rng(8)
        depths = rng.exponential(size=20000)
        rate = 2.0
        whole = np.array([advance_optical_depth(d, 1, rate, rate).event_fraction
                          if d <= rate else np.nan for d in depths])
        split = []
        for depth in depths:
            first = advance_optical_depth(depth, 0.4, rate, rate)
            if first.event_fraction is not None:
                split.append(first.event_fraction * 0.4)
            else:
                second = advance_optical_depth(first.remaining_depth, 0.6, rate, rate)
                split.append(np.nan if second.event_fraction is None
                             else 0.4 + 0.6 * second.event_fraction)
        np.testing.assert_allclose(whole, split, equal_nan=True)
        self.assertAlmostEqual(np.mean(depths) / rate, 1 / rate, delta=0.015)
        zero = advance_optical_depth(1, 5, 0, 0)
        self.assertIsNone(zero.event_fraction)
        self.assertEqual(zero.remaining_depth, 1)
        ramp = advance_optical_depth(0.25, 1, 0, 2)
        self.assertAlmostEqual(ramp.event_fraction, 0.5)

    def test_channel_selection_follows_cross_section_fractions(self):
        data = synthetic_data()
        rng = np.random.default_rng(9)
        counts = {"elastic": 0, "excitation": 0, "ionization": 0}
        for _ in range(3000):
            event = collide_electron(data, 1e20, velocity_at_energy(50), [0, 0], 1, 1, 5, rng)
            counts[event.kind] += 1
        for count in counts.values():
            self.assertAlmostEqual(count / 3000, 1 / 3, delta=0.03)

    def test_each_channel_conserves_energy_and_ionization_creates_a_pair(self):
        data = synthetic_data()
        incident = velocity_at_energy(50)
        for channel in range(3):
            with self.subTest(channel=channel):
                event = collide_electron(
                    data, 1e20, incident, [0.1, 0.2], 2, 7, 11, SelectedChannelRNG(channel)
                )
                outgoing_energy = 0.5 * ELECTRON_MASS * np.dot(
                    event.electron_velocity_m_per_s, event.electron_velocity_m_per_s
                ) / ELEMENTARY_CHARGE
                for product in event.products:
                    mass = ELECTRON_MASS if product.species == "electron" else ARGON_ATOMIC_MASS - ELECTRON_MASS
                    outgoing_energy += 0.5 * mass * np.dot(product.velocity_m_per_s, product.velocity_m_per_s) / ELEMENTARY_CHARGE
                    self.assertEqual(product.weight, 7)
                    self.assertEqual(product.parent_id, 11)
                self.assertAlmostEqual(
                    outgoing_energy + event.threshold_loss_ev + event.neutral_recoil_energy_ev,
                    event.incident_energy_ev, places=10,
                )
                if channel == 2:
                    self.assertEqual([product.species for product in event.products], ["electron", "argon_ion"])
                    self.assertEqual(event.threshold_loss_ev, 15)
                    electron, ion = event.products
                    final_momentum = (
                        ELECTRON_MASS * event.electron_velocity_m_per_s
                        + ELECTRON_MASS * electron.velocity_m_per_s
                        + (ARGON_ATOMIC_MASS - ELECTRON_MASS) * ion.velocity_m_per_s
                    )
                    np.testing.assert_allclose(
                        final_momentum, ELECTRON_MASS * incident, atol=1e-35,
                        err_msg="Ionization conserves momentum with the ion recoil",
                    )
                else:
                    self.assertEqual(event.products, ())
                    self.assertEqual(event.threshold_loss_ev, 10 if channel == 1 else 0)


if __name__ == "__main__":
    unittest.main()