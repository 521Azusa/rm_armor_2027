"""V5 integration without opening a camera or creating a GUI."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch, Mock
import numpy as np
import cv2 as cv

import main
from armor.hik import HikCamera
from armor.pose import Camera, GRID, BOARD4_SPAN_MM, solve
from armor.rotor import Ring
from armor.vehicle import FrameClock, Vehicle
from armor.rotor_view import RotorView


class LiveTest(unittest.TestCase):
    def setUp(self):
        self.cam = Camera.create((1440, 1080), BOARD4_SPAN_MM, main.HIK_CALIB)
        self.v = Vehicle(self.cam, 15)
        self.ring = Ring([20, 0, 2800], [0, 1, .18])

    def test_tilt_override(self):
        with patch("sys.argv", ["main.py", "hik", "--view", "rotor", "--tilt-deg", "-15",
                                "--jsonl", "unused.jsonl"]):
            self.assertEqual(main.parse().tilt_deg, -15)

    def test_stationary_and_invalid_tracks(self):
        for i in range(140):
            p = self.ring.centers(.75)
            self.v._collect([(4, p[0]), (7, p[3])])
        self.assertIsNone(self.v.rotor)
        for missing, flow in [(2, False), (1, True), (0, True)]:
            self.v.step(.01, [SimpleNamespace(missing=missing, flow=flow)])
            self.assertEqual(self.v.points, [])
        self.v.reset()
        self.assertFalse(self.v.samples)

    def test_metric_sweep_and_relock(self):
        for i, a in enumerate(np.linspace(-1, 1, 66)):
            xyz = self.ring.board(a, self.cam.xyz(GRID), np.deg2rad(15))
            obs = solve(self.cam, self.v.project(xyz), np.ones(10, bool))
            tr = SimpleNamespace(digit=4, last=SimpleNamespace(digit=4),
                                 flow=False, missing=0, observation=obs)
            self.v.step(i/30, [tr])
        self.assertIsNotNone(self.v.rotor)
        self.assertEqual(len(self.v.slots), 4)
        self.assertTrue(self.v.state.ready)
        self.assertEqual(self.v.state.observed, (0,))
        v = json.loads(json.dumps(self.v.record(), allow_nan=False))
        self.assertEqual(v["radius_mm"], 262)
        self.assertLessEqual(v["span_x_mm"], 524)
        self.assertAlmostEqual(v['omega_rad_s'], 60/65, places=3)
        self.assertIsNotNone(v['slots'][0]['forecast_px'])
        img = RotorView(self.v).render(np.zeros((1080, 1440, 3), 'uint8'), [], 2, 0, 1, 'test')
        self.assertEqual(img.shape, (810, 1440, 3))
        self.v.step(2.25, [])
        self.assertFalse(any(s["observed"] for s in self.v.slots))
        self.v.step(2.5, [])
        self.assertEqual(self.v.slots, [])
        self.v.step(2.6, [tr])
        self.assertEqual(self.v.state.epoch, 2)
        self.v.reset()
        self.assertIsNone(self.v.rotor)
        self.assertEqual(self.v.slots, [])

    def test_partial_sweep_initialization(self):
        # Keep the same angular sweep as the radius changes (60% of the diameter).
        half_angle = np.arcsin(0.6)
        for angle in np.linspace(-half_angle, half_angle, 36):
            point = np.array([262 * np.sin(angle), 0, 2700 - 262 * np.cos(angle)])
            self.v._collect([(4, point)])
            if self.v.rotor:
                break
        self.assertIsNotNone(self.v.rotor)
        self.assertGreaterEqual(self.v.spread, 288)
        self.assertLessEqual(self.v.spread, 0.6 * 524)
        np.testing.assert_allclose(self.v.rotor.ring.center, [0, 0, 2700], atol=0.5)

    def test_sdk_frequency_fallback(self):
        cap = HikCamera.__new__(HikCamera)
        cap.cam = Mock()
        cap.sdk = SimpleNamespace(MVCC_INTVALUE_EX=SimpleNamespace)
        cap.cam.MV_CC_GetIntValueEx.return_value = 1
        cap.enable_timing()
        self.assertEqual(cap.tick_hz, 0)
        def get(key, value):
            value.nCurValue = 1000000
            return 0
        cap.cam.MV_CC_GetIntValueEx.side_effect = get
        cap.enable_timing()
        self.assertEqual(cap.tick_hz, 1000000)

    def test_timebase_and_reset(self):
        clock = FrameClock()
        cap = SimpleNamespace(frame_number=2, ticks=1, tick_hz=1000)
        self.assertEqual(clock.update(cap, True, 3, 60), 0)
        cap.frame_number, cap.ticks = 5, 51
        self.assertAlmostEqual(clock.update(cap, True, 3.052, 60), .05)
        self.assertEqual(clock.source, 'device')
        cap.frame_number, cap.ticks = 1, 4
        self.assertAlmostEqual(clock.update(cap, True, 3.082, 60), .08)
        self.assertEqual(clock.source, 'host')
        clock = FrameClock()
        cap = Mock()
        cap.get.side_effect = [0, 40, 40]
        times = [clock.update(cap, False, 1, 50) for _ in range(3)]
        np.testing.assert_allclose(times, [0, .04, .06])

    def test_hik_entrypoint_and_release(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp) / "out.jsonl"
            args = ['main.py', 'hik', '--team', 'red', '--digit', '4,7', '--view', 'rotor',
                    '--jsonl', str(dest), '--exposure', '10000', '--gain', '8.0', '--limit', '2']
            with patch('sys.argv', args), patch('armor.hik.HikCamera') as init, redirect_stdout(StringIO()):
                cap = init.return_value
                cap.model, cap.fps = 'MV-CS016-10UC', 60
                cap.tick_hz = 0
                cap.frame_number, cap.ticks = 2, 0
                cap.arrival_ns = None
                cap.read.return_value = True, np.zeros((1080, 1440, 3), 'uint8')
                main.main()
                init.assert_called_once_with(10000, 8)
                cap.enable_timing.assert_called_once()
                cap.release.assert_called_once()
                a, b = map(json.loads, dest.read_text().splitlines())
                self.assertEqual(a["vehicle"]["tilt_deg"], 15)
                self.assertEqual(a["vehicle"]["slots"], [])
                self.assertGreater(b["capture_s"], a["capture_s"])
                self.assertEqual(a["span"], [105, 93])
                cap.reset_mock()
                cap.model = "unknown"
                with self.assertRaises(ValueError):
                    main.main()
                cap.release.assert_called_once()
