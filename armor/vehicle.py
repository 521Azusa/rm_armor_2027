"""Fixed-camera V5/V5.1. Only current, metric V4 observations may update the vehicle."""
from collections import deque
import cv2 as cv
import numpy as np
from .pose import OUTLINE
from .prediction import PanelPreview
from .moving import MovingRotor
from .rotor import DIGITS, OFFSETS, RADIUS_MM, HORIZON_S, Ring, Rotor, center_sample


class FrameClock:
    """Convert device ticks or video PTS to seconds. Fall back to grab time for USB."""
    def __init__(self):
        self.t = 0.0
        self.host = self.ticks = self.number = self.pts = None
        self.source = None

    def update(self, cap, live, arrival, fps):
        if live:
            now = getattr(cap, "arrival_ns", None)
            host = now * 1e-9 if now is not None else arrival
            ticks = getattr(cap, "ticks", None)
            number = getattr(cap, "frame_number", None)
            hz = getattr(cap, "tick_hz", 0)
            self.source = "host"
            if self.host is not None:
                dt = host - self.host
                if (hz and ticks is not None and self.ticks is not None
                        and number is not None and self.number is not None
                        and number > self.number and ticks > self.ticks):
                    device_dt = (ticks - self.ticks) / hz
                    if 0.25 * dt <= device_dt <= 4 * dt and abs(device_dt - dt) < 0.08:
                        dt = device_dt
                        self.source = "device"
                self.t += max(1e-6, dt)
            self.host, self.ticks, self.number = host, ticks, number
        else:
            pts = cap.get(cv.CAP_PROP_POS_MSEC) / 1000 if cap is not None else 0
            self.source = "fps"
            if self.pts is not None:
                dt = pts - self.pts
                if np.isfinite(dt) and dt > 0:
                    self.t += dt
                    self.source = "pts"
                else:
                    self.t += 1 / fps
            self.pts = pts
        return self.t


class Vehicle:
    MIN_POSITIONS = 12
    # Keep the angular coverage consistent when the vehicle radius changes.
    BIN_MM = RADIUS_MM / 20
    MIN_SPREAD_MM = round(1.1 * RADIUS_MM)
    SIDE_MM = 0.2 * RADIUS_MM

    def __init__(self, camera, tilt_deg, motion="fixed", horizon_s=HORIZON_S):
        if not .02 <= horizon_s <= .3:
            raise ValueError("预测时间范围为 20 到 300 ms")
        self.horizon_s = horizon_s
        self.forecast_ms = round(horizon_s * 1000)
        if motion not in ("fixed", "moving"):
            raise ValueError("未知运动模型")
        self.moving = motion == "moving"
        if not camera.metric or not camera.calibrated:
            raise ValueError("V5 需要匹配分辨率的相机标定和毫米灯框尺寸")
        self.camera = camera
        self.tilt_deg = float(tilt_deg)
        self.tilt = np.deg2rad(self.tilt_deg)
        self.generation = 0
        self.reset()

    def reset(self):
        self.generation += 1
        self.preview = PanelPreview()
        self.samples = deque(maxlen=120)
        self.state = None
        self.rotor = MovingRotor(self.camera, self.tilt) if self.moving else None
        self.hint = "等待清晰的板面位姿" if self.moving else "缓慢旋转，让板心扫过画面左右两侧"
        self.center_ahead = None
        self.points = []
        self.slots = []
        self.spread = self.positions = 0
        self.fit_error = None

    def _collect(self, points):
        if not points:
            return
        self.samples.extend(p.copy() for _, p in points)
        xyz = np.array(self.samples)
        # A stopped car showing two stationary plates must never initialise a circle.
        bins = np.rint(xyz[:, 0] / self.BIN_MM).astype(int)
        self.positions = len(np.unique(bins))
        self.spread = int(np.ptp(xyz[:, 0]))
        if self.positions < self.MIN_POSITIONS or self.spread < self.MIN_SPREAD_MM:
            return
        # Weight each lateral position equally and suppress depth jitter during slow sweeps.
        arc = np.array([np.median(xyz[bins == k], axis=0) for k in np.unique(bins)])
        try:
            ring = Ring.fit(arc)
            v = arc - ring.center
            height = v @ ring.down
            radial = np.linalg.norm(v - height[:, None] * ring.down, axis=1)
            residual = np.hypot(height, radial - ring.radius)
            if (ring.down[1] < 0.6 or np.percentile(v @ ring.front, 10) < 0
                    or np.count_nonzero(v @ ring.right < -self.SIDE_MM) < 3
                    or np.count_nonzero(v @ ring.right > self.SIDE_MM) < 3):
                self.hint = "两侧采样不足，请继续慢转"
                return
        except (ValueError, np.linalg.LinAlgError) as exc:
            self.hint = str(exc)
            return
        self.fit_error = float(np.median(residual))
        self.rotor = Rotor(ring)
        print(f"V5 已锁定转轴 | 轴心 {np.round(ring.center, 1)} mm | "
              f"拟合残差中位数 {self.fit_error:.1f} mm", flush=True)

    def project(self, xyz):
        return cv.projectPoints(np.float64(xyz), np.zeros(3), np.zeros(3),
                                self.camera.K, self.camera.D)[0][:, 0]

    def step(self, t, tracks):
        self.points, self.slots = [], []
        self.center_ahead = None
        observations = []
        locked = self.rotor is not None and self.rotor.ring is not None
        for tr in tracks:
            if (tr.missing or tr.flow or tr.digit not in DIGITS or tr.last.digit != tr.digit):
                continue
            try:
                point = center_sample(self.camera, tr.observation, allow_ambiguous=locked)
            except cv.error:
                continue
            if point is not None and np.isfinite(point).all() and point[2] > 0:
                self.points.append((tr.digit, point))
                if self.moving:
                    observations.append((tr.digit, tr.observation))
        if self.rotor is None:
            self._collect(self.points)
            if self.rotor is None:
                return
        self.state = s = self.rotor.step(t, observations if self.moving else self.points)
        if s is None:
            self.hint = "等待清晰的板面位姿" if self.moving else "保留转轴，等待重新识别"
            return
        self.hint = "跟踪中" if s.observed else "短时遮挡"
        ring = self.rotor.ring
        uv = self.project(ring.centers(s.phase))
        future = s.forecast(self.horizon_s)
        ahead = None
        if future is not None:
            shift = self.rotor.velocity * self.horizon_s if self.moving else np.zeros(3)
            if ring.center[2] + shift[2] > ring.radius + 80:
                self.center_ahead = ring.center + shift
                ahead = self.project(ring.centers(future) + shift)
        for i, angle in enumerate(s.phase + OFFSETS):
            quad = self.project(ring.board(angle, self.camera.xyz(OUTLINE), self.tilt))
            self.slots.append(dict(slot="ABCD"[i], digit=DIGITS[i],
                                   observed=i in s.observed, center_px=uv[i].tolist(),
                                   outline_px=quad.tolist(),
                                   forecast_px=None if ahead is None else ahead[i].tolist()))

    def record(self):
        s = self.state
        ring = self.rotor.ring if self.rotor else None
        velocity = self.rotor.velocity if self.moving and s is not None and s.ready else None
        return dict(motion="moving" if self.moving else "fixed",
                    velocity_mm_s=velocity.tolist() if velocity is not None else None,
                    forecast_center_mm=self.center_ahead.tolist() if self.center_ahead is not None else None,
                    reprojection_rms_px=self.rotor.rms if self.moving else None,
                    generation=self.generation, status=self.hint, radius_mm=RADIUS_MM,
                    tilt_deg=self.tilt_deg, positions=self.positions,
                    span_x_mm=self.spread, samples=len(self.samples), fit_median_mm=self.fit_error,
                    axis_center_mm=ring.center.tolist() if ring else None,
                    axis_down=ring.down.tolist() if ring else None,
                    epoch=s.epoch if s else None, age_s=s.age if s else None,
                    phase_rad=s.phase if s else None, omega_rad_s=s.omega if s else None,
                    forecast_ms=self.forecast_ms, slots=self.slots)
