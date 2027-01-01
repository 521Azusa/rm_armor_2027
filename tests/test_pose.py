import unittest
from pathlib import Path
import cv2 as cv
import numpy as np
from armor.pose import BOARD4_SPAN_MM, Camera, PoseEngine, GRID, measure, solve
from armor.detect import Detector
from armor.tracker import Tracker
from armor.pose_view import PoseView


class PoseTest(unittest.TestCase):
    def setUp(self):
        cv.setNumThreads(4)
        self.cam = Camera.create((640, 480), BOARD4_SPAN_MM)

    def test_lamp_centrelines(self):
        xyz = self.cam.xyz(GRID)
        np.testing.assert_allclose(xyz[9] - xyz[8], [105, 0, 0])
        np.testing.assert_allclose(xyz[1] - xyz[0], [0, 93, 0])
        self.assertAlmostEqual(xyz[3, 0] - xyz[0, 0], 105 * 15 / 17)

    def observations(self, angle):
        r = np.float64([0.06, np.radians(angle), 0.04])
        t = np.float64([32, -10, 680])
        uv = cv.projectPoints(self.cam.xyz(GRID), r, t, self.cam.K, self.cam.D)[0][:, 0]
        return r, t, uv

    def test_projection_and_visibility(self):
        for angle in [10, 45, -60, 80]:
            r, t, uv = self.observations(angle)
            for hidden in [[], [2, 3, 9], [0, 1, 8]]:
                mask = np.ones(10, bool)
                mask[hidden] = False
                obs = solve(self.cam, uv, mask)
                self.assertTrue(np.array_equal(mask, obs.used))
                self.assertIsNotNone(obs.pose)
                np.testing.assert_allclose(obs.pose.t.ravel(), t, atol=0.001)
                np.testing.assert_allclose(obs.pose.r.ravel(), r, atol=0.001)

    def test_outliers(self):
        r, t, uv = self.observations(27)
        uv[3] += [30, -11]
        obs = solve(self.cam, uv, np.ones(10, bool))
        self.assertFalse(obs.used[3])
        self.assertLess(obs.pose.rms, 0.001)
        mask = np.zeros(10, bool)
        mask[[0, 4, 7, 3]] = True
        self.assertIsNone(solve(self.cam, uv, mask).pose)

    def test_sticker_occlusion(self):
        f = cv.imread(str(Path(__file__).resolve().parents[1] / "samples/board4.png"))
        d = Detector(team="red")
        tr = Tracker()
        engine = PoseEngine(Camera.create(f.shape[1::-1], BOARD4_SPAN_MM))
        det = d(f)
        q = det[0].quad
        ts = tr.step(det, f)
        engine.step(f, ts)
        self.assertEqual(ts[0].observation.used.sum(), 10)
        self.assertIsNotNone(ts[0].observation.pose)
        f[:, 790:900] = 30
        pts, valid = measure(f, q, "red")
        self.assertEqual(list(np.flatnonzero(~valid)), [2, 3, 9])
        self.assertIsNotNone(solve(engine.camera, pts, valid).pose)
        blank = np.zeros_like(f)
        self.assertFalse(measure(blank, q, "red")[1].any())
        ts = tr.step([], blank)
        engine.step(blank, ts)
        self.assertIsNone(ts[0].observation)
        view = PoseView()
        view.camera = engine.camera
        self.assertEqual(view.render(blank, ts, 1, 1, 1, "测试").shape, (810, 1440, 3))

    def test_rotated_start(self):
        f = cv.imread(str(Path(__file__).resolve().parents[1] / "samples/board4.png"))[
            690:1500, 60:990
        ]
        detector = Detector(team="red")
        for angle in (60, 90, 150, 180):
            M = cv.getRotationMatrix2D((470, 420), angle, 0.3)
            M[:, 2] -= [150, 180]
            image = cv.warpAffine(f, M, (640, 480))
            det = detector(image)[0]
            self.assertEqual(det.digit, 4)
            obs = solve(self.cam, *measure(image, det.quad, "red"))
            self.assertIsNotNone(obs.pose)
            self.assertLess(abs((obs.pose.angles[2] + angle + 180) % 360 - 180), 3)

    def test_recovery_needs_fresh_pixels(self):
        f = cv.imread(str(Path(__file__).resolve().parents[1] / "samples/board4.png"))
        det = Detector(team="red")(f)
        tr = Tracker()
        engine = PoseEngine(Camera.create(f.shape[1::-1], BOARD4_SPAN_MM))
        ts = tr.step(det, f)
        engine.step(f, ts)
        f[750:1470, 790:920] = 30
        # Force an absent proposal to isolate V4 from the V3 tracker.
        ts[0].missing = 1
        engine.step(f, ts)
        obs = ts[0].observation
        self.assertTrue(obs.recovered)
        self.assertEqual(obs.record()["rejected_ids"], [2, 3, 9])
        self.assertIsNotNone(obs.pose)
        ts[0].missing = 1
        engine.step(np.zeros_like(f), ts)
        self.assertIsNone(ts[0].observation)

    def test_normal_jump_confirmation(self):
        engine = PoseEngine(self.cam)

        def observation(deg):
            return solve(self.cam, self.observations(deg)[2], np.ones(10, bool))

        first = observation(20).pose
        suspect = observation(-20)
        self.assertIs(engine.confirm(1, suspect, first), first)
        self.assertTrue(suspect.pending)
        self.assertIsNone(suspect.pose)
        restored = observation(19)
        self.assertIs(engine.confirm(1, restored, first), restored.pose)
        self.assertNotIn(1, engine.pending)
        engine.confirm(1, observation(-20), first)
        confirmed = observation(-21)
        self.assertIs(engine.confirm(1, confirmed, first), confirmed.pose)
        self.assertFalse(confirmed.pending)

    def test_camera_profile(self):
        import json, tempfile

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "camera.json"
            path.write_text(
                json.dumps(
                    dict(
                        size=[640, 480],
                        K=[[610, 0, 318], [0, 612, 242], [0, 0, 1]],
                        dist=[-0.1, 0.05, 0, 0, 0],
                        span_mm=[110, 95],
                    )
                )
            )
            with self.assertRaises(ValueError):
                Camera.create((1280, 720), calib=path)
            camera = Camera.create((640, 480), calib=path, default_span=BOARD4_SPAN_MM)
            np.testing.assert_array_equal(camera.span, [110, 95])
            override = Camera.create((640, 480), BOARD4_SPAN_MM, path)
            np.testing.assert_array_equal(override.span, [105, 93])
            profile = json.loads(path.read_text())
            del profile["span_mm"]
            path.write_text(json.dumps(profile))
            fallback = Camera.create((640, 480), calib=path, default_span=BOARD4_SPAN_MM)
            np.testing.assert_array_equal(fallback.span, [105, 93])
            self.assertTrue(camera.calibrated and camera.metric)
            r, t, _ = self.observations(25)
            uv = cv.projectPoints(camera.xyz(GRID), r, t, camera.K, camera.D)[0][:, 0]
            obs = solve(camera, uv, np.ones(10, bool))
            np.testing.assert_allclose(obs.pose.t.ravel(), t, atol=0.001)
