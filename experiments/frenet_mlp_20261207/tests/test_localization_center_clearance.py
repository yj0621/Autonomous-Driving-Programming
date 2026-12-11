"""Regression tests for map-consistent localization near static boundaries."""
import importlib.util
import os
from pathlib import Path
import unittest

import numpy as np

# The same test can run against the development candidate or installed source.
default = Path(__file__).resolve().parent.parent / 'project/sensor_localization_core.py'
path = Path(os.environ.get('LOCALIZATION_CORE_UNDER_TEST', str(default)))
spec = importlib.util.spec_from_file_location('localization_core_under_test', path)
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)


class CenterClearanceTests(unittest.TestCase):
    def setUp(self):
        free = np.zeros((100, 100), dtype=bool)
        free[20:80, 20:80] = True
        self.field = core.LikelihoodField(free, .1, [0., 0., 0.])
        axis = np.linspace(2.1, 7.8, 40)
        self.wall_points = np.vstack([
            np.c_[np.full(40, 1.95), axis],
            np.c_[np.full(40, 7.95), axis],
            np.c_[axis, np.full(40, 1.95)],
            np.c_[axis, np.full(40, 7.95)],
        ])

    def register_wall(self, center_x):
        pose = np.array([center_x, 5., 0.])
        return self.field.register(pose, self.wall_points - pose[:2])

    def test_map_consistent_pose_near_wall_is_publishable(self):
        fit, quality = self.register_wall(2.02)
        self.assertTrue(quality['scan_fit_valid'])
        self.assertTrue(quality['center_free'])
        self.assertGreater(quality['body_clearance_m'], 0.)
        self.assertLess(quality['body_clearance_m'], .12)
        self.assertTrue(quality['accepted'])

    def test_occupied_center_still_rejected_even_with_matching_wall_points(self):
        fit, quality = self.register_wall(.8)
        self.assertTrue(quality['scan_fit_valid'])
        self.assertFalse(quality['center_free'])
        self.assertFalse(quality['accepted'])

    def test_normal_free_pose_remains_accepted(self):
        _, quality = self.register_wall(4.)
        self.assertTrue(quality['accepted'])

    def test_bad_or_insufficient_scan_still_rejected(self):
        pose = np.array([4., 5., 0.])
        _, quality = self.field.register(pose, np.zeros((20,2)))
        self.assertFalse(quality['accepted'])
        _, quality = self.field.register(pose, np.zeros((100,2)))
        self.assertFalse(quality['accepted'])


if __name__ == '__main__':
    unittest.main()
