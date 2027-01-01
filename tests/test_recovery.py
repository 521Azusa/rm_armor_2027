import unittest
import cv2 as cv
import numpy as np
from armor.print_panel import recover_print, recheck
from armor.detect import Detector, Detection, Reading, suppress_duplicates
from armor.tracker import Tracker
from pathlib import Path
from main import record


class RecoveryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv.setNumThreads(4)
        image = cv.imread(str(Path(__file__).resolve().parents[1] / "samples/board4.png"))
        cls.small = cv.resize(image, (160, 213), interpolation=cv.INTER_AREA)
        cls.detector = Detector(team="red")

    def test_local_measurement(self):
        f = self.small
        (d,) = self.detector(f)
        tracker = Tracker()
        tracker.step([d], f)
        tracker.step([d], f)
        moved = cv.warpAffine(f, np.float32([[1, 0, 6], [0, 1, -4]]), f.shape[1::-1])
        (t,) = tracker.step([], moved)
        self.assertEqual(record(t)["status"], "local")
        np.testing.assert_allclose(t.quad.mean(0), d.quad.mean(0) + [6, -4], atol=2)
        (t,) = tracker.step([], np.zeros_like(f))
        self.assertEqual(record(t)["status"], "predicted")
        self.assertIsNone(recheck(moved, t.quad, "blue"))

    def test_candidate_on_print(self):
        b, g, r = cv.split(self.small)
        result = recover_print(r, g, b, 11)
        self.assertIsNotNone(result)
        self.assertGreater(result[1], 0.7)
        self.assertIsNone(recover_print(g, g, g, 11))

    def test_nested_regions(self):
        q = np.float32([[20, 10], [140, 13], [146, 124], [26, 116]])
        board = Detection("red", Reading(q, 4, 0.92), None, 0.86, 0.94)
        fragment = Detection("red", Reading(q * 0.6 + 23, 4, 0.6), None, 0.88, 0.35)
        separate = Detection("red", Reading(q + np.float32([130, 0]), 4, 0.86), None, 0.84, 0.88)
        kept = suppress_duplicates([fragment, board, separate])
        self.assertEqual(len(kept), 2)
        self.assertIs(kept[0], board)
        self.assertIs(kept[1], separate)
