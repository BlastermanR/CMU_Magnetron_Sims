import copy
import tempfile
import unittest
from pathlib import Path

import yaml

from magnetron.config.loader import load_config


CONFIG = Path(__file__).resolve().parents[1] / "config"
PIC = {
    "time_step_s": 1e-11,
    "out_of_plane_depth_m": 0.01,
    "initial_density_per_m3": 1e15,
    "macro_particle_weight": 1e5,
    "electron_temperature_ev": 2.0,
    "ion_temperature_ev": 0.026,
}


class PICConfigurationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.hardware = yaml.safe_load((CONFIG / "hardware.yaml").read_text())
        self.settings = yaml.safe_load((CONFIG / "simulation.yaml").read_text())

    def load(self):
        for name, data in (("hardware.yaml", self.hardware), ("simulation.yaml", self.settings)):
            (self.directory / name).write_text(yaml.safe_dump(data), encoding="utf-8")
        return load_config(self.directory)

    def enable_pic(self):
        self.settings["field_updates"]["plasma_feedback"] = True
        self.settings["pic"] = copy.deepcopy(PIC)

    def test_legacy_config_defaults_to_reference_mode(self):
        self.settings.pop("field_updates")
        config = self.load()
        self.assertFalse(config.field_updates["plasma_feedback"])
        self.assertIsNone(config.pic)

    def test_pic_loads_seed_density_and_prescribed_drive_defaults(self):
        self.enable_pic()
        config = self.load()
        self.assertTrue(config.field_updates["plasma_feedback"])
        self.assertEqual(config.pic.initial_density_per_m3, 1e15)
        self.assertEqual(config.pic.drive_mode, "prescribed")
        self.assertIsNone(config.pic.output_interval_s)

    def test_pic_requires_positive_finite_numeric_seed_and_timestep_settings(self):
        self.enable_pic()
        for key in PIC:
            with self.subTest(missing=key):
                saved = self.settings["pic"].pop(key)
                with self.assertRaisesRegex(ValueError, "missing"):
                    self.load()
                self.settings["pic"][key] = saved
            for value in (0, -1, True, float("nan"), float("inf"), "1 s"):
                with self.subTest(key=key, value=value):
                    self.settings["pic"][key] = value
                    with self.assertRaises(ValueError):
                        self.load()
                self.settings["pic"][key] = PIC[key]

    def test_rejects_unsupported_drive_invalid_options_and_disabled_feedback(self):
        self.enable_pic()
        for key, value in (("drive_mode", "circuit"), ("output_interval_s", False),
                           ("time_step_ms", 1)):
            with self.subTest(key=key):
                self.settings["pic"][key] = value
                with self.assertRaises(ValueError):
                    self.load()
                self.settings["pic"].pop(key)
        self.settings["field_updates"]["plasma_feedback"] = False
        with self.assertRaises(ValueError):
            self.load()

    def test_runner_raises_when_pic_solver_is_not_implemented(self):
        from magnetron.simulation.runner import run_particles

        self.enable_pic()
        config = self.load()
        with self.assertRaisesRegex(NotImplementedError, "PIC plasma feedback"):
            run_particles(config, None, None, None, None, None, None)


if __name__ == "__main__":
    unittest.main()