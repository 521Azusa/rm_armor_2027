"""Presentation state for the observed panel shown in the V5.2 detail view."""
import cv2 as cv
import numpy as np
from .rotor import OFFSETS


class PanelPreview:
    """Select a readable panel for the zoom. No feedback to the vehicle estimator."""
    def __init__(self):
        self.epoch = None
        self.index = None
        self.path = None
        self.distance = None
        self.status = "WAIT"
        self.reason = "等待板面位姿"

    def update(self, vehicle, size):
        s = vehicle.state
        self.path = self.distance = None
        if s is None:
            self.index = self.epoch = None
            self.status, self.reason = "WAIT", vehicle.hint
            return
        if self.epoch != s.epoch:
            self.epoch = s.epoch
            self.index = None
        w, h = size
        # Select by visible area, with a margin to avoid alternating at a crossover.
        areas = {}
        for i in s.observed:
            slot = vehicle.slots[i]
            x, y = slot["center_px"]
            if 0 <= x < w and 0 <= y < h:
                areas[i] = abs(cv.contourArea(np.float32(slot["outline_px"])))
        if not areas:
            self.status, self.reason = "HOLD", "本帧无有效观测"
            return
        largest = max(areas, key=areas.get)
        if self.index not in areas or areas[largest] > 1.18 * areas[self.index]:
            self.index = largest
        i = self.index
        ring = vehicle.rotor.ring
        self.distance = float(np.linalg.norm(ring.centers(s.phase)[i]))
        self.status = "HOLD"
        if vehicle.center_ahead is None:
            self.reason = "等待稳定的运动估计"
            return
        # Sample the SAME physical slot along the translation + rotation forecast.
        fraction = np.linspace(0, 1, 17)
        phases = s.phase + OFFSETS[i] + fraction * s.omega * vehicle.horizon_s
        centers = ring.center + fraction[:, None] * (vehicle.center_ahead - ring.center)
        path = vehicle.project(centers + ring.radius * ring.radial(phases))
        if not np.isfinite(path).all() or np.any(path < 0) or np.any(path >= [w, h]):
            self.reason = "预测轨迹超出画面"
            return
        self.path = path
        self.status, self.reason = "TRACK", "当前板心与预测轨迹"

    def record(self):
        return dict(status=self.status, reason=self.reason,
                    slot="ABCD"[self.index] if self.index is not None else None,
                    distance_mm=self.distance, path_px=None if self.path is None else self.path.tolist())
