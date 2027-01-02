import unittest

import numpy as np

from magnetron.particles.integrators import advance_boris


class BorisTests(unittest.TestCase):
    def test_electric_acceleration_uses_the_sign_of_each_species(self):
        field = lambda x, y, t: (2.0, 0, 0, 0, 0, 0)
        for charge_to_mass in (-3.0, 3.0):
            with self.subTest(charge_to_mass=charge_to_mass):
                position, velocity = advance_boris(
                    [0, 0], [0, 0, 0], charge_to_mass, 0, 0.2, field
                )
                np.testing.assert_allclose(velocity, [charge_to_mass * 0.4, 0, 0])
                np.testing.assert_allclose(position, [charge_to_mass * 0.04, 0])

    def test_ballistic_partial_interval_uses_birth_time_and_all_velocity_components(self):
        calls = []
        def field(x, y, time):
            calls.append(time)
            return (0, 0, 0, 0, 0, 0)

        position, velocity = advance_boris([1, 2], [3, 4, 5], -1, 0.7, 0.2, field)
        np.testing.assert_allclose(position, [1.6, 2.8])
        np.testing.assert_allclose(velocity, [3, 4, 5])
        self.assertAlmostEqual(calls[0], 0.8, msg="Field is sampled at the partial-step midpoint")

    def test_magnetic_rotation_conserves_speed_and_converges_to_gyro_orbit(self):
        field = lambda x, y, t: (0, 0, 0, 0, 0, 1)
        for charge_to_mass in (-1.0, 1.0):
            errors = []
            for steps in (20, 80):
                position = np.zeros(2)
                velocity = np.array([1.0, 0, 0])
                dt = 1.0 / steps
                for step in range(steps):
                    position, velocity = advance_boris(
                        position, velocity, charge_to_mass, step * dt, dt, field
                    )
                self.assertAlmostEqual(np.linalg.norm(velocity), 1.0, places=12)
                expected = [np.sin(1), charge_to_mass * (np.cos(1) - 1)]
                errors.append(np.linalg.norm(position - expected))
                self.assertEqual(np.sign(position[1]), -np.sign(charge_to_mass))
            self.assertLess(errors[1], errors[0] / 10, "Gyro orbit converges under refinement")

    def test_zero_duration_returns_state_without_sampling_field(self):
        def field(*args):
            raise AssertionError("Zero duration must not sample the field")
        position, velocity = advance_boris([1, 2], [3, 4, 5], -1, 2, 0, field)
        np.testing.assert_array_equal(position, [1, 2])
        np.testing.assert_array_equal(velocity, [3, 4, 5])


if __name__ == "__main__":
    unittest.main()