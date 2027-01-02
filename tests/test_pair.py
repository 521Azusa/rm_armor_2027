"""Regression cases for the two printed plates and their shared outline."""
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2 as cv
import numpy as np

from armor.detect import Detector
from armor.pose import Camera, PoseEngine, BOARD4_SPAN_MM
from armor.print_panel import recheck, recover_print
from armor.tracker import Tracker
from main import parse, record

ROOT = Path(__file__).resolve().parents[1]


class PairTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv.setNumThreads(4)
        cls.detector = Detector(team="red")
        cls.seven = cv.imread(str(ROOT / "samples/board7.png"))
        cls.four = cv.imread(str(ROOT / "samples/board4.png"))[770:1440, 151:919]
        cls.cam = Camera.create((640, 480), BOARD4_SPAN_MM)

    def scene(self, panels):
        f = np.full((480, 640, 3), 60, np.uint8)
        for digit, x, y in panels:
            patch = self.four if digit == 4 else self.seven
            f[y - 72 : y + 72, x - 81 : x + 81] = cv.resize(
                patch, (162, 144), interpolation=cv.INTER_AREA
            )
        return f

    def test_filters_and_override(self):
        for opts, expected in [(("4,7",), {4, 7}), (("4,7", "--digit", "7"), {7}), (("4",), {4})]:
            with patch(
                "sys.argv",
                ["main.py", "hik", "--digit", *opts, "--limit", "1", "--jsonl", "unused.jsonl"],
            ):
                args = parse()
            self.assertEqual(args.digit, expected)
            self.assertEqual(args.default_span, BOARD4_SPAN_MM)

    def test_rotated_seven(self):
        for angle in (0, 60, 90, 135, 180, 270):
            matrix = cv.getRotationMatrix2D((432, 385), angle, 0.26)
            matrix[:, 2] -= [112, 145]
            f = cv.warpAffine(self.seven, matrix, (640, 480))
            (det,) = self.detector(f)
            self.assertEqual(det.digit, 7)
            self.assertGreater(det.seven_score, 0.85)
            ts = Tracker().step([det], f)
            PoseEngine(self.cam).step(f, ts)
            obs = ts[0].observation
            self.assertEqual(obs.used.sum(), 10)
            self.assertLess(abs((obs.pose.angles[2] + angle + 180) % 360 - 180), 4)
            self.assertGreater(record(ts[0])["grid7"], record(ts[0])["grid4"])

    def test_both_stickers_keep_identity(self):
        tracker = Tracker()
        engine = PoseEngine(self.cam)
        ids = {}
        for x in range(144, 497, 22):
            frame = self.scene([(4, x, 125), (7, 640 - x, 345)])
            ts = tracker.step(self.detector(frame), frame)
            engine.step(frame, ts)
            self.assertEqual(sorted(t.digit for t in ts), [4, 7])
            for t in ts:
                self.assertEqual(ids.setdefault(t.digit, t.id), t.id)
                self.assertLess(abs(t.center[0] - (x if t.digit == 4 else 640 - x)), 14)
                self.assertIsNotNone(t.observation.pose)
                self.assertEqual(t.observation.used.sum(), 10)

    def test_weak_and_local_recovery(self):
        f = self.scene([(7, 320, 240)])
        dark = cv.convertScaleAbs(f, alpha=0.45)
        (d,) = Detector(team="red", model=None)(dark)
        self.assertEqual(d.digit, 7)
        b, g, r = cv.split(f)
        self.assertIsNotNone(recover_print(r, g, b, 11, digit=7))
        self.assertIsNone(recheck(f, d.quad, "red", 4))
        self.assertIsNotNone(recheck(f, d.quad, "red", 7))
        tr = Tracker()
        for _ in range(2):
            tr.step(self.detector(f), f)
        (t,) = tr.step([], self.scene([(7, 325, 240)]))
        self.assertTrue(t.local)
        self.assertEqual(t.digit, 7)
        self.assertGreater(t.last.seven_score, 0.8)

    def test_seven_covered_then_replaced(self):
        f = self.scene([(7, 320, 240)])
        tracker = Tracker()
        engine = PoseEngine(self.cam)
        for _ in range(2):
            ts = tracker.step(self.detector(f), f)
            engine.step(f, ts)
        original = ts[0].id
        f[:, 371:] = 55
        ts = tracker.step([], f)
        engine.step(f, ts)
        self.assertEqual(ts[0].digit, 7)
        self.assertIsNotNone(ts[0].observation.pose)
        self.assertEqual(ts[0].observation.record()["rejected_ids"], [2, 3, 9])
        f = self.scene([(4, 320, 240)])
        ts = tracker.step(self.detector(f), f)
        engine.step(f, ts)
        observed = [(t.digit, t.id) for t in ts if t.observation and t.observation.pose]
        self.assertEqual(len(observed), 1)
        self.assertEqual(observed[0][0], 4)
        self.assertNotEqual(observed[0][1], original)
