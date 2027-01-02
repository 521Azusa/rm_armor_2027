"""V5.1 moving-centre regression tests with independently constructed camera poses."""
import json
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import cv2 as cv
import numpy as np
import main
from armor.pose import BOARD4_SPAN_MM, Camera, GRID, solve
from armor.rotor_view import RotorView
from armor.vehicle import Vehicle


class MovingTest(unittest.TestCase):
    def setUp(self):
        self.cam = Camera.create((1440, 1080), BOARD4_SPAN_MM, main.HIK_CALIB)
        self.v = Vehicle(self.cam, 15, motion="moving")
        self.c = np.array([-210., 20., 2850.])
        self.vel = np.array([410., -32., 160.])
        self.rot = cv.Rodrigues(np.array([0., 0., -.06]))[0] @ cv.Rodrigues(np.array([.21, 0., 0.]))[0]

    def scene(self, center, angle, one=False):
        slots, tracks = [], []
        for i, digit in enumerate([4, 7, 4, 7]):
            a = angle + i * np.pi/2
            r = self.rot @ cv.Rodrigues(np.array([0., -a, 0.]))[0]
            p = center - 262 * r[:, 2]
            slots.append(p)
            board = r @ cv.Rodrigues(np.array([-np.pi/12, 0., 0.]))[0]
            if board[:, 2] @ p < .4*np.linalg.norm(p):
                continue
            uv = self.v.project(p + self.cam.xyz(GRID) @ board.T)
            obs = solve(self.cam, uv, np.ones(10, bool))
            self.assertIsNotNone(obs.pose)
            tracks.append(SimpleNamespace(digit=digit, last=SimpleNamespace(digit=digit),
                                          observation=obs, missing=0, flow=False))
        if one:
            tracks = [min(tracks, key=lambda tr: tr.observation.pose.t[2,0])]
        return np.array(slots), tracks

    def test_moving_init_wrap_switch_and_forecast(self):
        for i in range(70):
            t = i/32 + (i%3)*.001
            c = self.c + self.vel*t
            a = .68 + 3.6*t
            _, tracks = self.scene(c, a)
            self.v.step(t, tracks[::-1])
            self.assertIsNotNone(self.v.state)
            self.assertEqual(self.v.state.epoch, 1)
            if t < .3:
                continue
            data = json.loads(json.dumps(self.v.record(), allow_nan=False))
            np.testing.assert_allclose(data["axis_center_mm"], c, atol=3)
            np.testing.assert_allclose(data["velocity_mm_s"], self.vel, atol=30)
            self.assertAlmostEqual(data["omega_rad_s"], 3.6, delta=.08)
            expected, _ = self.scene(c + .1*self.vel, a + .36)
            estimated = [s["forecast_px"] for s in data["slots"]]
            np.testing.assert_allclose(estimated, self.v.project(expected), atol=4)
        self.assertEqual(self.v.record()["motion"], "moving")

    def test_translation_does_not_create_yaw(self):
        # A large change of viewing ray should not create an apparent spin.
        for t in np.arange(0, 1.5, 1/30):
            c = self.c + np.array([560., 0., 0.])*t
            _, tracks = self.scene(c, .58, one=True)
            self.v.step(t, tracks)
        self.assertEqual(len(self.v.state.observed), 1)
        self.assertAlmostEqual(self.v.state.omega, 0, delta=.05)
        np.testing.assert_allclose(self.v.record()['forecast_center_mm'], c+[56,0,0], atol=5)

    def test_loss_reacquire_at_different_center_and_reset(self):
        for i in range(8):
            _, tracks = self.scene(self.c + self.vel*i/30, .7 + .03*i)
            self.v.step(i/30, tracks)
        self.v.step(.3, [])
        self.assertEqual(self.v.state.observed, ())
        self.assertIsNotNone(self.v.center_ahead)
        self.v.step(.36, [])
        self.assertIsNone(self.v.center_ahead)
        self.v.step(.5, [])
        self.assertIsNone(self.v.record()['axis_center_mm'])
        self.assertFalse(self.v.slots)
        other = self.c + [600, 50, -250]
        self.v.step(.53, self.scene(other, .8)[1])
        self.assertEqual(self.v.state.epoch, 2)
        np.testing.assert_allclose(self.v.record()['axis_center_mm'], other, atol=.5)
        self.assertIsNone(self.v.center_ahead)
        self.v.reset()
        self.assertEqual(self.v.generation, 2)
        self.assertIsNone(self.v.record()['velocity_mm_s'])
        self.assertFalse(self.v.slots)

    def test_stop_and_reverse(self):
        for i in range(90):
            u = min(i, 30, 90-i)/30
            c, a = self.c+self.vel*u, .7+1.7*u
            self.v.step(i/30, self.scene(c, a)[1])
            if i == 59:
                self.assertAlmostEqual(self.v.state.omega, 0, delta=.08)
                self.assertLess(np.linalg.norm(self.v.rotor.velocity), 30)
        self.assertAlmostEqual(self.v.state.omega, -1.7, delta=.08)
        np.testing.assert_allclose(self.v.rotor.velocity, -self.vel, atol=30)
        self.assertEqual(self.v.state.epoch, 1)

    def test_bad_observations_cannot_initialize_or_shift_center(self):
        _, tracks = self.scene(self.c, .68)
        tr = tracks[0]
        tr.observation.pose.ambiguous = True
        self.v.step(.01, [tr])
        self.assertIsNone(self.v.state)
        tr.observation.pose.ambiguous = False
        self.v.step(.04, tracks)
        self.assertIsNotNone(self.v.state)
        tr.digit = tr.last.digit = 7
        self.v.step(.07, [tr])
        self.assertFalse(self.v.state.observed)
        _, bad = self.scene(self.c+[700, 20, 0], .68)
        self.v.step(.10, bad)
        self.assertFalse(self.v.state.observed)
        np.testing.assert_allclose(self.v.rotor.ring.center, self.c, atol=.5)
        with self.assertRaises(ValueError):
            self.v.step(.10, [])

    def test_ui_and_mode(self):
        view = RotorView(self.v)
        for i in range(5):
            self.v.step(i/30, self.scene(self.c + self.vel*i/30, .65 + .05*i)[1] if i else [])
            image = view.render(np.zeros((1080,1440,3), 'uint8'), [], i, 0, 1, 'test')
            self.assertEqual(image.shape, (810,1440,3))
        args = ['main.py', 'hik', '--view', 'rotor', '--jsonl', 'unused.jsonl']
        with patch('sys.argv', args):
            self.assertEqual(main.parse().motion, 'moving')
        with patch('sys.argv', args + ['--motion', 'fixed']):
            self.assertEqual(main.parse().motion, 'fixed')


if __name__ == "__main__":
    unittest.main()
