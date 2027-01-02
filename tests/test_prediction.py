"""V5.2 prediction time, panel continuity, visualisation and loss handling."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import json
import numpy as np

import main
from armor.pose import BOARD4_SPAN_MM, Camera
from armor.prediction_view import PredictionView
from armor.rotor import Ring, State
from armor.vehicle import Vehicle


class PreviewTest(TestCase):
    def setUp(self):
        cam = Camera.create((1440, 1080), BOARD4_SPAN_MM, main.HIK_CALIB)
        self.v = Vehicle(cam, 15, "moving", horizon_s=.15)
        self.ring = Ring([0, 0, 2700], [0, 1, 0])
        self.size = (1440, 1080)

    def update(self, observed=(0, 3), epoch=1, ready=True, area_ratio=.96, velocity=450.):
        v = self.v
        v.rotor.ring = self.ring
        v.rotor.velocity = np.array([velocity, 0., 0.])
        state = State(epoch, .65, 2., observed, 0., ready)
        with patch.object(v.rotor, "step", return_value=state):
            v.step(1., [])
        for i in (0, 3):
            w = 100 * (1 if i == 0 else area_ratio)
            q = np.array([[-w,-40],[w,-40],[w,40],[-w,40]])
            v.slots[i]["outline_px"] = (v.slots[i]["center_px"] + q).tolist()
        v.preview.update(v, self.size)
        return v.preview

    def test_arc_uses_same_slot_timestamps_and_translation(self):
        p = self.update()
        self.assertEqual(p.status, "TRACK")
        self.assertEqual(p.index, 0)
        self.assertEqual(self.v.record()["forecast_ms"], 150)
        path = np.array(json.loads(json.dumps(p.record(), allow_nan=False))["path_px"])
        for i, t in enumerate(np.linspace(0, .15, len(path))):
            expected = self.ring.centers(.65 + 2*t) + [450*t, 0, 0]
            np.testing.assert_allclose(path[i], self.v.project(expected)[0])
        np.testing.assert_allclose(path[-1], self.v.slots[0]['forecast_px'])
        self.assertGreater(np.linalg.norm(path[8] - (path[0]+path[-1])/2), .5)

    def test_no_switch_for_small_area_change(self):
        self.assertEqual(self.update().index, 0)
        self.assertEqual(self.update(area_ratio=1.10).index, 0)
        self.assertEqual(self.update(area_ratio=1.25).index, 3)
        self.assertEqual(self.update(observed=(0,)).index, 0)
        self.assertEqual(self.update(epoch=2, area_ratio=1.02).index, 3)

    def test_out_of_view_no_stale_path(self):
        p = self.update()
        self.assertIsNotNone(p.path)
        self.assertIsNone(self.update(velocity=9500).path)
        self.assertEqual(p.status, "HOLD")
        self.assertIsNone(self.update(ready=False).path)
        self.assertIsNone(self.update(observed=()).path)
        self.assertIsNone(p.distance)
        self.v.reset()
        self.assertEqual(self.v.preview.status, "WAIT")
        self.assertIsNone(self.v.preview.index)

    def test_render_all_states_and_preserve_raw(self):
        view = PredictionView(self.v)
        raw = np.zeros((1080, 1440, 3), 'uint8')
        for args in [None, dict(ready=False), dict(), dict(observed=())]:
            if args is not None:
                self.update(**args)
            frame = view.render(raw, [], 1, 0, 1.0, '测试')
            self.assertEqual(frame.shape, (810, 1440, 3))
            self.assertFalse(raw.any())

    def test_entrypoint(self):
        with patch("sys.argv", ["main.py", "hik", "--view", "prediction",
                                "--forecast-ms", "150", "--jsonl", "unused.jsonl"]):
            args = main.parse()
            self.assertEqual(args.forecast_ms, 150)
            self.assertEqual(args.calib, main.HIK_CALIB)
            self.assertEqual(args.digit, {4,7})
        for t in [.01, .301, np.nan]:
            with self.assertRaises(ValueError):
                Vehicle(self.v.camera, 15, "moving", horizon_s=t)
