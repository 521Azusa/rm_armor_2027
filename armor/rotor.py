"""V5 fixed-axis prototype. Camera coordinates in mm, angles in radians, time in s."""
from dataclasses import dataclass
import cv2 as cv
import numpy as np
from .pose import GRID
from scipy.optimize import least_squares

DIGITS = (4, 7, 4, 7)
OFFSETS = np.arange(4) * (np.pi / 2)
RADIUS_MM = 262.0
DEFAULT_TILT_DEG = 15.0
HORIZON_S = 0.100


def center_sample(camera, obs, *, allow_ambiguous=False):
    """Return only measured centres. A planar normal ambiguity need not move the centre."""
    if (not camera.calibrated or not camera.metric or obs is None or obs.pending
            or obs.pose is None or obs.recovered):
        return None
    point = obs.pose.t.ravel()
    if obs.pose.ambiguous:
        if not allow_ambiguous:
            return None
        _, _, solutions, _ = cv.solvePnPGeneric(
            camera.xyz(GRID[obs.used]), obs.uv[obs.used].astype(float),
            camera.K, camera.D, flags=cv.SOLVEPNP_IPPE)
        if len(solutions) < 2 or not all(np.linalg.norm(t.ravel() - point) < 20
                                         for t in solutions):
            return None
    return point


@dataclass
class Ring:
    center: np.ndarray
    down: np.ndarray
    radius: float = RADIUS_MM

    def __post_init__(self):
        self.center = np.asarray(self.center, float).reshape(3)
        self.down = np.asarray(self.down, float).reshape(3)
        if (not np.isfinite(np.r_[self.center, self.down, self.radius]).all()
                or self.radius <= 0 or np.linalg.norm(self.down) < 1e-8):
            raise ValueError("无效的转轴或半径")
        self.down = self.down / np.linalg.norm(self.down)
        toward = -self.center + self.down * (self.down @ self.center)
        if np.linalg.norm(toward) <= self.radius or self.center[2] <= self.radius:
            raise ValueError("相机应在旋转圆外且整圈位于镜头前方")
        self.front = toward / np.linalg.norm(toward)
        self.right = np.cross(self.front, self.down)

    @classmethod
    def fit(cls, samples, radius=RADIUS_MM):
        """Fit the plane and a known-radius circle to a broad sweep of V4 translations."""
        points = np.asarray(samples, float)
        if (points.ndim != 2 or points.shape[1] != 3 or len(points) < 12
                or not np.isfinite(points).all() or np.any(points[:, 2] <= 0)):
            raise ValueError("至少需要 12 个有效的相机系板心")
        origin = np.mean(points, axis=0)
        _, s, axes = np.linalg.svd(points - origin, full_matrices=False)
        if s[1] / np.sqrt(len(points)) < 0.055 * radius:
            raise ValueError("旋转覆盖不足，请采集左右两侧的板心")
        down = axes[2] if axes[2, 1] >= 0 else -axes[2]
        plane = (points - origin) @ axes[:2].T
        seed = np.linalg.lstsq(2 * plane, (plane**2).sum(axis=1), rcond=None)[0]
        fit = least_squares(lambda c: np.linalg.norm(plane - c, axis=1) - radius,
                            seed, loss="soft_l1", f_scale=10)
        error = np.hypot(fit.fun, (points - origin) @ down)
        if not fit.success or np.percentile(error, 90) > radius * 0.08:
            raise ValueError("板心与固定圆不符，请核对尺寸、相机位置与转轴")
        return cls(origin + fit.x @ axes[:2], down, radius)

    def radial(self, angles):
        a = np.asarray(angles)[..., None]
        return np.cos(a) * self.front + np.sin(a) * self.right

    def centers(self, phase):
        return self.center + self.radius * self.radial(phase + OFFSETS)

    def board(self, angle, xy, tilt):
        """Tilt is positive for an upward facing normal. It never changes the centre."""
        radial = self.radial(angle)
        tangent = np.cross(radial, self.down)
        vertical = self.down * np.cos(tilt) + radial * np.sin(tilt)
        return self.center + self.radius * radial + xy[:, :2] @ np.stack([tangent, vertical])

    def bearing(self, point):
        v = np.asarray(point, float).reshape(3) - self.center
        x, z = v @ self.right, v @ self.front
        error = np.hypot(v @ self.down, np.hypot(x, z) - self.radius)
        if not np.isfinite(error) or error > 0.12 * self.radius:
            return None
        return np.arctan2(x, z)


@dataclass(frozen=True)
class State:
    epoch: int
    phase: float
    omega: float
    observed: tuple
    age: float
    ready: bool

    def forecast(self, horizon=HORIZON_S):
        return self.phase + self.omega * horizon if self.ready else None


class Rotor:
    """One vehicle, with session-relative labels. Never feed predictions back as data."""
    def __init__(self, ring):
        self.ring = ring
        self.history = []
        self.epoch = 0
        self.last = -np.inf
        self.omega = 0.0

    def step(self, t, measurements):
        """Provide (digit, V4 tvec in mm) pairs once per capture, even for empty frames."""
        if not np.isfinite(t) or t <= self.last:
            raise ValueError("采集时间必须严格递增")
        self.last = t
        if self.history and t - self.history[-1][0] > 0.18:
            self.history.clear()
            self.omega = 0.0
        prior = None
        if self.history:
            time, angle = self.history[-1]
            prior = angle + self.omega * (t - time)
        matches = {}
        for digit, point in measurements:
            if digit not in DIGITS:
                continue
            bearing = self.ring.bearing(point)
            if bearing is None:
                continue
            if prior is None:
                # A is the 4 nearest the front direction at initialisation (modulo pi).
                prior = (bearing - OFFSETS[DIGITS.index(digit)] + np.pi / 2) % np.pi - np.pi / 2
            delta = (bearing - OFFSETS - prior + np.pi) % (2 * np.pi) - np.pi
            slot = min((i for i, d in enumerate(DIGITS) if d == digit), key=lambda i: abs(delta[i]))
            if abs(delta[slot]) < min(np.deg2rad(30), abs(matches.get(slot, np.inf))):
                matches[slot] = delta[slot]
        if matches:
            if not self.history:
                self.epoch += 1
            phase = prior + np.mean(list(matches.values()))
            self.history = [(s, a) for s, a in self.history if t - s <= 0.25]
            self.history.append((t, phase))
            if len(self.history) >= 2:
                times, angles = np.array(self.history).T
                dt = times - times.mean()
                self.omega = float(dt @ (angles - angles.mean()) / (dt @ dt))
        if not self.history:
            return None
        time, angle = self.history[-1]
        age = t - time
        ready = len(self.history) >= 3 and time - self.history[0][0] >= 0.06 and age <= 0.10
        return State(self.epoch, angle + self.omega * age, self.omega, tuple(sorted(matches)), age, ready)
