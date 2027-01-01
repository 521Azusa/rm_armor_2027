import unittest
from pathlib import Path
import cv2 as cv
import numpy as np
from armor.detect import Detector, Detection, Reading
from armor.synthetic import UNIT, panel
from armor.tracker import Tracker
from armor.view import Dashboard
from armor.demo import frames, trajectory
from main import record

ROOT = Path(__file__).resolve().parents[1]


class TestVision(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv.setNumThreads(4)
        cls.detector = Detector()
        cls.frame = cv.imread(str(ROOT / "samples/reference.png"))

    def test_reference(self):
        for scale in [0.8, 1, 2.2]:
            image = cv.resize(self.frame, None, fx=scale, fy=scale)
            (d,) = self.detector(image)
            self.assertEqual((d.team, d.edge.digit, d.net.digit), ("red", 1, 1))
            np.testing.assert_allclose(d.quad.mean(0) / scale, [150, 253], atol=2)
            self.assertTrue(cv.isContourConvex(d.quad))
        self.assertEqual(Detector(team="blue")(self.frame), [])
        dark = cv.convertScaleAbs(self.frame, alpha=0.5)
        self.assertEqual(Detector(threshold=35)(dark)[0].digit, 1)

    def test_traditional_only(self):
        (d,) = Detector(model=None)(self.frame)
        self.assertEqual(d.digit, 1)
        self.assertIsNone(d.net)

    def test_digits(self):
        for i in range(10):
            p = panel(i, width=0.32 if i == 1 else 0.52)
            frame = np.stack((p, p // 2, p // 5), axis=-1)
            (d,) = self.detector(frame)
            self.assertEqual((d.team, d.edge.digit, d.net.digit), ("blue", i, i))

    def test_distractors(self):
        a = np.zeros((240, 320, 3), np.uint8)
        self.assertEqual(self.detector(a), [])
        cv.rectangle(a, (50, 50), (180, 190), (0, 55, 245), 6)
        self.assertEqual(self.detector(a), [])
        cv.circle(a, (115, 120), 33, (0, 45, 255), -1)
        self.assertEqual(self.detector(a), [])
        cv.rectangle(a, (50, 50), (180, 190), (0, 55, 245), -1)
        self.assertEqual(self.detector(a), [])

    def test_crossing(self):
        def create(x, d):
            r = Reading(UNIT * 20 + [x, 20], d, 0.95)
            return Detection("red", r, None, 0.85)

        tracker = Tracker()
        for i in range(15):
            a, b = create(15 + 5 * i, 1), create(85 - 5 * i, 2)
            ts = tracker.step([b, a] if i % 2 else [a, b])
            self.assertEqual({t.id: t.last.digit for t in ts}, {1: 1, 2: 2})

    def test_timeout_and_view(self):
        tracker = Tracker(hold=2)
        dash = Dashboard()
        for i, det in enumerate([self.detector(self.frame), [], [], []]):
            ts = tracker.step(det)
            out = dash.render(self.frame, ts, i + 1, 4, 1.2, "测试")
            self.assertEqual(out.shape, (810, 1440, 3))
            if i in (1, 2):
                self.assertTrue(record(ts[0])["predicted"])
                self.assertIsNone(record(ts[0])["edge"])
        self.assertEqual(ts, [])

    def test_synthetic_motion(self):
        tracker = Tracker()
        ids = {}
        errors = [[], []]
        for i, f in enumerate(frames()):
            tracks = tracker.step(self.detector(f))
            self.assertEqual(len(tracks), 2)
            for j, q in trajectory(i):
                team = ["red", "blue"][j]
                (t,) = [x for x in tracks if x.last.team == team]
                ids.setdefault(team, t.id)
                self.assertEqual(t.id, ids[team])
                self.assertEqual(t.digit, [1, 3][j])
                self.assertEqual(t.missing > 0, j == 0 and 61 <= i <= 64)
                if not t.missing:
                    for k, r in enumerate([t.last.edge, t.last.net]):
                        self.assertEqual(r.digit, [1, 3][j])
                        errors[k].extend(np.linalg.norm(r.quad - q, axis=1))
        for e in errors:
            self.assertEqual(len(e), 1904)
            self.assertLess(np.mean(e), 1.5)
        print(
            "Synthetic mean Euclidean corner errors (px):",
            *[round(float(np.mean(e)), 3) for e in errors]
        )


if __name__ == "__main__":
    unittest.main()
