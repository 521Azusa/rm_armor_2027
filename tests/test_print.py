import unittest
from pathlib import Path
import cv2 as cv
import numpy as np
from armor.detect import Detector
from armor.tracker import Tracker
from armor.geometry import projected_center
from armor.view import CornerView
from main import record

ROOT = Path(__file__).resolve().parents[1]


class PrintTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv.setNumThreads(4)
        cls.im = cv.imread(str(ROOT / "samples/board4.png"))
        cls.d = Detector()

    def test_four_leds(self):
        (t,) = Tracker().step(self.d(self.im), self.im)
        self.assertEqual((t.last.team, t.digit), ("red", 4))
        self.assertGreater(t.last.four_score, 0.9)
        np.testing.assert_allclose(
            t.leds, [[237, 850], [844, 855], [837, 1354], [238, 1380]], atol=4
        )
        self.assertTrue(cv.isContourConvex(t.quad))
        self.assertEqual(record(t)["status"], "measured")
        for mode in ["auto", "lines"]:
            result = CornerView(mode).render(self.im, [t], 1, 1, 0, "测试")
            self.assertEqual(result.shape, (810, 1440, 3))

    def test_dark_print(self):
        small = cv.resize(self.im, (256, 341), interpolation=cv.INTER_AREA)
        dark = cv.convertScaleAbs(small, alpha=0.48)
        for detector in [self.d, Detector(model=None)]:
            (t,) = detector(dark)
            self.assertEqual(t.digit, 4)
            self.assertGreater(t.four_score, 0.7)

    def test_diagonal_center(self):
        q = np.float32([[20, 35], [90, 17], [80, 83], [21, 70]])
        center = projected_center(q)
        for k in range(2):
            p = q[k + 2] - q[k]
            u = center - q[k]
            self.assertAlmostEqual(float(p[0] * u[1] - p[1] * u[0]), 0, delta=0.002)

    def test_optical_flow_then_loss(self):
        tracker = Tracker(2)
        f = cv.resize(self.im, (384, 512))
        (t,) = tracker.step(self.d(f), f)
        c = t.center.copy()
        moved = cv.warpAffine(f, np.float32([[1, 0, 7], [0, 1, -5]]), f.shape[1::-1])
        (t,) = tracker.step([], moved)
        self.assertEqual(record(t)["status"], "flow")
        np.testing.assert_allclose(t.center, c + [7, -5], atol=1.0)
        blank = np.zeros_like(f)
        (t,) = tracker.step([], blank)
        self.assertEqual(record(t)["status"], "predicted")
        self.assertIsNone(record(t)["led_corners"])
        self.assertEqual(tracker.step([], blank), [])

    def test_background(self):
        a = self.im.copy()
        a[760:1450, 150:920] = 25
        self.assertEqual(self.d(a), [])


if __name__ == "__main__":
    unittest.main()
