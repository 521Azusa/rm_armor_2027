"""V5 is independent of V4's frame-to-frame track IDs."""
import unittest
import numpy as np
from armor.rotor import Ring, Rotor, DIGITS, center_sample
from armor.pose import BOARD4_SPAN_MM, GRID, Camera, solve
from tools.v5_preview import ROOT, project


class RotorTest(unittest.TestCase):
    def setUp(self):
        self.ring = Ring([50, -30, 2900], [0.04, 1, 0.15])
        self.track = Rotor(self.ring)

    def test_fit_and_spacing(self):
        pts = self.ring.center + self.ring.radius * self.ring.radial(np.linspace(-1.1, 1.1, 50))
        fit = Ring.fit(pts)
        np.testing.assert_allclose(fit.center, self.ring.center, atol=1e-6)
        np.testing.assert_allclose(fit.down, self.ring.down)
        p = fit.centers(0.3)
        self.assertAlmostEqual(np.linalg.norm(p[0] - p[2]), 524)
        self.assertAlmostEqual(np.linalg.norm(p[0] - p[1]), np.sqrt(2) * 262)
        np.testing.assert_allclose(fit.centers(0.3 + np.pi), p[[2, 3, 0, 1]])
        for tilt in [-0.4, 0, 0.3]:
            corners = fit.board(0.3, np.array([[-50, -45], [50, 45]]), tilt)
            np.testing.assert_allclose(corners.mean(axis=0), p[0])

    def test_refuse_bad_sweeps(self):
        for pts in [[], np.tile([0, 0, 2500], (20, 1)),
                    self.ring.center + self.ring.radius * self.ring.radial(np.linspace(-0.1, 0.1, 50)),
                    self.ring.center + 500 * self.ring.radial(np.linspace(-2, 2, 50))]:
            with self.assertRaises(ValueError):
                Ring.fit(pts)

    def test_wrap_and_handoff_in_both_directions(self):
        for speed in [-3.4, 2.0]:
            tracker = Rotor(self.ring)
            for i in range(180):
                time = i / 30 + 0.001 * (i % 3)
                phase = speed * time
                pts = self.ring.centers(phase)
                front = np.argmin(np.linalg.norm(pts, axis=1))
                state = tracker.step(time, [(DIGITS[front], pts[front])])
                self.assertEqual(state.observed, (front,))
                self.assertAlmostEqual(state.phase, phase)
                if i >= 3:
                    self.assertAlmostEqual(state.forecast(), phase + 0.1 * speed)

    def test_reversal_and_stop(self):
        for i in range(41):
            angle = 0.04 * min(i, 24 - i) if i <= 24 else 0
            state = self.track.step(i / 30, [(4, self.ring.centers(angle)[0])])
            if i == 24:
                self.assertLess(state.omega, 0)
        self.assertAlmostEqual(state.omega, 0)

    def test_double_measurement_and_wrong_digit(self):
        pts = self.ring.centers(0.7)
        state = self.track.step(0, [(7, pts[3]), (4, pts[0]), (4, pts[0])])
        self.assertEqual(state.observed, (0, 3))
        state = self.track.step(0.03, [(7, pts[0]), (4, self.ring.center)])
        self.assertEqual(state.observed, ())
        self.assertAlmostEqual(state.phase, 0.7)

    def test_loss_reset_and_timestamps(self):
        for t in [0, 0.04, 0.08]:
            self.track.step(t, [(4, self.ring.centers(t)[0])])
        state = self.track.step(0.14, [])
        self.assertEqual(state.observed, ())
        self.assertAlmostEqual(state.forecast(), 0.24)
        self.assertIsNone(self.track.step(0.21, []).forecast())
        self.assertIsNone(self.track.step(0.28, []))
        state = self.track.step(0.31, [(4, self.ring.centers(0.3)[2])])
        self.assertEqual(state.epoch, 2)
        self.assertIsNone(state.forecast())
        with self.assertRaises(ValueError):
            self.track.step(0.31, [])

    def test_pnp_center_gate(self):
        cam = Camera.create((1440, 1080), BOARD4_SPAN_MM, ROOT/'config/mv-cs016-10uc.json')
        xyz = self.ring.board(0.4, cam.xyz(GRID), 0.2)
        obs = solve(cam, project(cam, xyz), np.ones(10, bool))
        self.assertIsNotNone(obs.pose)
        obs.pose.ambiguous = True
        self.assertIsNone(center_sample(cam, obs))
        np.testing.assert_allclose(center_sample(cam, obs, allow_ambiguous=True),
                                   self.ring.centers(0.4)[0], atol=0.01)
        obs.pose.t[2] += 80
        self.assertIsNone(center_sample(cam, obs, allow_ambiguous=True))
        obs.pending = True
        obs.pose.ambiguous = False
        self.assertIsNone(center_sample(cam, obs))
