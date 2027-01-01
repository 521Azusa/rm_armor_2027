import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

import main
from armor.pose import Camera, GRID, solve


class HikCalibrationTest(unittest.TestCase):
    def args(self, *args):
        with patch("sys.argv", ["main.py", *args, "--jsonl", "unused.jsonl"]):
            return main.parse()

    def test_source_selection(self):
        self.assertIsNone(self.args("0").calib)
        self.assertIsNone(self.args("samples/board4.png").calib)
        self.assertEqual(str(self.args("hik", "--calib", "custom.json").calib), "custom.json")
        self.assertEqual(self.args("hik").calib, main.HIK_CALIB)
        with self.assertRaises(ValueError):
            Camera.create((640, 480), calib=main.HIK_CALIB)

    def test_off_axis_pose(self):
        args = self.args("hik")
        cam = Camera.create((1440, 1080), calib=args.calib, default_span=args.default_span)
        self.assertTrue(cam.calibrated)
        np.testing.assert_equal(cam.span, [105, 93])
        self.assertEqual(cam.D.size, 5)
        np.testing.assert_allclose(cam.K[:2, 2], [693.49, 544.42], atol=.005)
        np.testing.assert_allclose(cam.K.diagonal()[:2], [2323.50, 2323.08], atol=.005)
        r = np.float64([.05, .35, .08])
        t = np.float64([295, -140, 1300])
        uv = cv.projectPoints(cam.xyz(GRID), r, t, cam.K, cam.D)[0][:, 0]
        pose = solve(cam, uv, np.ones(10, bool)).pose
        self.assertIsNotNone(pose)
        np.testing.assert_allclose(pose.t.ravel(), t, atol=.001)
