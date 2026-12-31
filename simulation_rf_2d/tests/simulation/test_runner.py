import unittest
from types import SimpleNamespace

from magnetron.simulation.runner import run_particles


class RunnerTests(unittest.TestCase):
    def test_runner_raises_when_pic_solver_is_not_implemented(self):
        config = SimpleNamespace(field_updates={"plasma_feedback": True})
        with self.assertRaisesRegex(NotImplementedError, "PIC plasma feedback"):
            run_particles(config, None, None, None, None, None, None)


if __name__ == "__main__":
    unittest.main()