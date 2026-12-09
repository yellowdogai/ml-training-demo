"""The notebook's module offers the YCS cluster as a third choice, without calling any service."""

import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yd_common  # noqa: E402

try:
    import yd_training_ui as ui
except ImportError:   # the notebook's packages (ipywidgets, matplotlib) aren't installed
    ui = None


@unittest.skipIf(ui is None, "needs the notebook's packages")
class YcsChoiceTest(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.dict(ui._state, {"cloud": "ycs"})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_every_choice_is_a_cloud_train_py_knows(self):
        self.assertEqual(set(ui.SETUPS), {"aws", "gcp", "ycs"})
        self.assertLessEqual(set(ui.SETUPS), set(yd_common.clouds()))

    def test_the_cluster_s_settings_drive_the_steps(self):
        config = ui._config()
        self.assertIn("instance_types", config)
        self.assertEqual(ui._locations(config), [config["region"]])
        self.assertIn(config["instance_types"][0], ui._machine(config))
        self.assertEqual(ui._at_once(config), min(config["agents"], config["max_gpus"]))

    def test_set_up_and_clean_up_use_configure_ycs(self):
        self.assertEqual(ui.SETUPS["ycs"]["setup"], "configure_ycs.py")
        self.assertTrue(callable(ui._set_up_ycs))
        self.assertTrue(callable(ui.configure_ycs.apply) and callable(ui.configure_ycs.teardown))


if __name__ == "__main__":
    unittest.main()
