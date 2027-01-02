import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt

from magnetron.config.loader import load_config
from magnetron.diagnostics.viewer import plot_run
from magnetron.particles.population import seed_neutral_population
from magnetron.simulation.runner import run_particles


def smoke_config():
    """Keep the six-step runner tests independent of the notebook settings."""
    config = load_config()
    return replace(
        config,
        simulation={**config.simulation, "duration_s": 5.5e-11},
        pic=replace(
            config.pic, time_step_s=1e-11, macro_particle_weight=1e9,
            output_interval_s=2e-11,
        ),
    )


class RunnerTests(unittest.TestCase):
    def test_seeded_run_and_restart_replay_even_with_a_partial_final_timestep(self):
        config = smoke_config()
        def seed_with_wall_impact(*args, **kwargs):
            population, report = seed_neutral_population(*args, **kwargs)
            # Put the first electron one micrometre above the target face.
            population.positions_m[0] = [0, config.geometry.target_thickness_m + 1e-6]
            population.velocities_m_per_s[0] = [0, -1e6, 0]
            return population, report

        with (
            tempfile.TemporaryDirectory() as directory,
            patch("magnetron.simulation.runner.seed_neutral_population", side_effect=seed_with_wall_impact),
        ):
            base = Path(directory)
            full = base / "full"
            resumed = base / "resumed"
            expected = run_particles(config, full)
            paused = run_particles(config, resumed, steps=2)
            self.assertEqual(paused["steps"], 2)
            self.assertEqual(paused["impact_count"], 1, "The wall hit predates the checkpoint")
            self.assertLess(paused["time_s"], config.simulation["duration_s"])

            actual = run_particles(config, resumed, resume=True)
            self.assertEqual(actual, expected)
            self.assertEqual(actual["time_s"], config.simulation["duration_s"])
            self.assertEqual(actual["steps"], 6)
            self.assertEqual(actual["impact_count"], 1, "Resume must not record the hit again")
            diagnostics = json.loads((resumed / "diagnostics.json").read_text())
            self.assertEqual(len(diagnostics["impacts"]), 1)
            self.assertIn("phase_cycles", diagnostics["impacts"][0])
            self.assertTrue(diagnostics["samples"][0]["potential_v"])
            self.assertEqual(len(diagnostics["step_budgets"]), actual["steps"])
            for budget in diagnostics["step_budgets"]:
                self.assertAlmostEqual(budget["charge_residual_c"], 0, delta=1e-24)
                self.assertAlmostEqual(budget["particle_energy_residual_j"], 0, delta=1e-18)
            figure = plot_run(resumed)
            self.assertEqual(figure.axes[0].get_title().split()[0], "Potential")
            self.assertEqual(figure.axes[1].get_title(), "Target ion impacts")
            plt.close(figure)
            # Exercise the weighted ion histogram even in a short smoke run.
            diagnostics["impacts"].append({
                "species": "argon_ion", "boundary": {"surface_id": "Target"},
                "energy_ev": 50.0, "weight": 8.0,
            })
            (resumed / "diagnostics.json").write_text(json.dumps(diagnostics))
            figure = plot_run(resumed)
            self.assertEqual(sum(bar.get_height() for bar in figure.axes[1].patches), 8)
            plt.close(figure)
            self.assertAlmostEqual(actual["charge_balance_c"], 0.0, delta=1e-24)
            self.assertTrue(actual["electron_collisions_enabled"])
            self.assertFalse(actual["ion_collisions_enabled"])

            baseline = json.loads((full / "checkpoint.json").read_text())
            restarted = json.loads((resumed / "checkpoint.json").read_text())
            for key in ("particles", "next_id", "collision_rng", "impacts", "samples"):
                self.assertEqual(restarted[key], baseline[key], f"{key} must replay on resume")

            changed = replace(config, pic=replace(config.pic, output_interval_s=1e-9))
            with self.assertRaisesRegex(ValueError, "has changed"):
                run_particles(changed, resumed, resume=True)

    def test_output_cadence_does_not_change_collisionless_physics(self):
        config = smoke_config()
        sparse = replace(config, pic=replace(config.pic, output_interval_s=1e-9))
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            run_particles(config, base / "normal", collisionless=True)
            run_particles(sparse, base / "sparse", collisionless=True, track_id_stride=1)
            normal_state = json.loads((base / "normal" / "checkpoint.json").read_text())
            sparse_state = json.loads((base / "sparse" / "checkpoint.json").read_text())
            self.assertGreater(len(normal_state["samples"]), len(sparse_state["samples"]))
            self.assertEqual(normal_state["particles"], sparse_state["particles"])
            self.assertEqual(normal_state["collision_rng"], sparse_state["collision_rng"])
            self.assertEqual(normal_state["impacts"], sparse_state["impacts"])
            self.assertGreater(len(sparse_state["samples"][0]["tracks"]), len(normal_state["samples"][0]["tracks"]))
