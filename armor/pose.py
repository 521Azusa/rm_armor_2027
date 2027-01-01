"""Planar 10-point measurement and pose, independent of V3's identity classifier."""
from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np
import cv2 as cv
from .pose_recovery import transport, verify
from .detect import Detection, Reading

# Perpendicular distances between opposite lamp centrelines on the red 4 print.
BOARD4_SPAN_MM = (105.0, 93.0)
OUTLINE = np.float32([[0, 0], [17, 0], [17, 15], [0, 15]])
GRID = np.float32(
    [[1, 0], [1, 15], [16, 15], [16, 0], [4, 0], [4, 15], [13, 15], [13, 0], [0, 7.5], [17, 7.5]]
)
LAMPS = np.vstack((GRID[:8], np.float32([[0, 7], [0, 8], [17, 7], [17, 8]])))
WINDOW = np.mgrid[-8:9, -8:9][::-1].transpose(1, 2, 0).astype("f") * 0.058
RADIUS = np.linalg.norm(WINDOW, axis=2)
CORE = RADIUS <= 0.37
RIM = RADIUS > 0.48


def project(h, xy):
    return cv.perspectiveTransform(np.asarray(xy, "f").reshape(1, -1, 2), h)[0]


def measure(frame, quad, team):
    """Map each lamp neighbourhood into the frame, then independently refine its peak."""
    H = cv.getPerspectiveTransform(OUTLINE, quad.astype("f"))
    windows = LAMPS[:, None, None, :] + WINDOW
    coords = project(H, windows).reshape(12 * 17, 17, 2)
    patch = cv.remap(frame, coords, None, cv.INTER_LINEAR).reshape(12, 17, 17, 3).astype("f")
    b, g, r = patch.transpose(3, 0, 1, 2)
    main, other = (r, b) if team == "red" else (b, r)
    brightness = 0.55 * main + 0.45 * g
    # LED cores saturate white. Only the surrounding glow needs to carry team colour.
    hue = main - 0.5 * (other + g)
    colour = np.percentile(hue, (85,), axis=(1, 2))[0]
    background = np.percentile(brightness[:, RIM], 22, axis=1)
    peak = brightness[:, CORE].max(axis=1)
    contrast = peak - background
    threshold = background + 0.42 * contrast
    w = np.maximum(0, brightness - threshold[:, None, None]) ** 2
    w *= np.exp(-1.8 * RADIUS**2)
    mass = w.sum((1, 2))
    delta = (WINDOW * w[..., None]).sum((1, 2)) / np.maximum(mass[:, None], 1e-6)
    uv = coords.reshape(12, 17, 17, 2)[:, 8, 8]
    h, wid = frame.shape[:2]
    inside = (uv[:, 0] >= 1) & (uv[:, 0] < wid - 1) & (uv[:, 1] >= 1) & (uv[:, 1] < h - 1)
    # Reject flat patches, off-centre peaks, low chroma and very faint halo residue.
    good = (
        inside
        & (colour > 12)
        & (contrast > max(13.0, 0.18 * np.median(contrast)))
        & (peak > max(40.0, 0.40 * np.median(peak)))
        & (np.linalg.norm(delta, axis=1) < 0.36)
    )
    centres = LAMPS + delta
    valid = np.r_[good[:8], good[8] & good[9], good[10] & good[11]]
    pts = np.vstack([centres[:8], centres[8:10].mean(0), centres[10:].mean(0)])
    pts[~valid] = GRID[~valid]
    return project(H, pts), valid


def sufficient(mask):
    ids = np.flatnonzero(mask)
    if len(ids) < 5:
        return False
    p = GRID[ids]
    # Require coverage in both directions, not just a count of collinear samples.
    return np.ptp(p[:, 0]) >= 8 and np.ptp(p[:, 1]) >= 14 and cv.contourArea(cv.convexHull(p)) > 82


@dataclass
class Camera:
    K: np.ndarray
    D: np.ndarray
    span: np.ndarray
    calibrated: bool
    metric: bool

    @classmethod
    def create(cls, size, span=None, calib=None, *, default_span=None):
        w, h = size
        focal = 0.90 * max(w, h)
        K = np.float64([[focal, 0, (w - 1) / 2], [0, focal, (h - 1) / 2], [0, 0, 1]])
        D = np.zeros(5)
        if calib is not None:
            data = json.loads(Path(calib).read_text())
            if not all(k in data for k in ["K", "dist", "size"]) or data["size"] != [w, h]:
                raise ValueError("相机标定需包含 K、dist 和与输入一致的 size")
            K = np.asarray(data["K"], float).reshape(3, 3)
            D = np.asarray(data["dist"], float).reshape(-1)
            if (
                K[0, 0] <= 0
                or K[1, 1] <= 0
                or D.size not in (4, 5, 8, 12, 14)
                or not np.isfinite(K).all()
                or not np.isfinite(D).all()
            ):
                raise ValueError("无效的相机标定")
            if span is None:
                span = data.get("span_mm")
        if span is None:
            span = default_span
        s = np.asarray([1.0, 15 / 17] if span is None else span, float)
        if s.shape != (2,) or not np.isfinite(s).all() or min(s) <= 0:
            raise ValueError("请检查灯框宽高")
        return cls(K, D, s, calib is not None, span is not None)

    def xyz(self, grid):
        xy = (np.asarray(grid, float) / [17, 15] - 0.5) * self.span
        return np.column_stack((xy, np.zeros(len(xy))))

    @property
    def unit(self):
        return "mm" if self.metric else "width"


@dataclass
class Pose:
    r: np.ndarray
    t: np.ndarray
    rms: float
    projected: np.ndarray
    axis: np.ndarray
    angles: np.ndarray
    ambiguous: bool

    def record(self):
        return dict(
            rvec=self.r.ravel().tolist(),
            translation=self.t.ravel().tolist(),
            yaw_pitch_roll_deg=self.angles.tolist(),
            rms_px=self.rms,
            ambiguous=bool(self.ambiguous),
            outline_px=self.projected.tolist(),
            axes_px=self.axis.tolist(),
        )


@dataclass
class Observation:
    uv: np.ndarray
    visible: np.ndarray
    used: np.ndarray
    pose: Pose | None
    recovered: bool = False
    pending: bool = False

    def record(self):
        return dict(
            pending=self.pending,
            recovered=self.recovered,
            points_px=[p.tolist() if v else None for p, v in zip(self.uv, self.visible)],
            valid_ids=np.flatnonzero(self.used).tolist(),
            rejected_ids=np.flatnonzero(~self.used).tolist(),
            pose=None if self.pose is None else self.pose.record(),
        )


def solve(camera, uv, visible, previous=None):
    """IPPE hypotheses, positive depth, robust residual rejection and temporal disambiguation."""
    used = visible.copy()
    obs = Observation(uv, visible, used, None)
    if not sufficient(used):
        return obs
    K, D = camera.K, camera.D
    model = camera.xyz(GRID)
    length = max(1.0, float(np.ptp(uv[used], axis=0).max()))
    tol = max(1.65, 0.018 * length)
    ids = np.flatnonzero(used)
    if len(ids) >= 6:
        flat = cv.undistortPoints(uv[ids].astype(float).reshape(-1, 1, 2), K, D, P=K)
        # Near-collinear minimal subsets (two LED rows) can spuriously reject
        # an endpoint. Preserve a consistent global fit before sampling.
        H, _ = cv.findHomography(GRID[ids], flat, 0)
        if H is None:
            return obs
        residual = np.linalg.norm(project(H, GRID[ids]) - flat[:, 0], axis=1)
        if residual.max() > 0.65 * tol:
            H, inliers = cv.findHomography(
                GRID[ids], flat, cv.RANSAC, tol, maxIters=100, confidence=0.995
            )
            if H is None:
                return obs
            used[ids[inliers.ravel() == 0]] = False
    for _ in range(3):
        if not sufficient(used):
            return obs
        obj = model[used]
        img = uv[used].astype(float)
        result = cv.solvePnPGeneric(obj, img, K, D, flags=cv.SOLVEPNP_IPPE)
        candidates = []
        for r, t in zip(result[1], result[2]):
            if not np.isfinite(r).all() or not np.isfinite(t).all():
                continue
            r, t = cv.solvePnPRefineLM(obj, img, K, D, r.copy(), t.copy())
            R = cv.Rodrigues(r)[0]
            if not np.isfinite(R).all() or not np.isfinite(t).all():
                continue
            if np.min((model @ R.T + t.ravel())[:, 2]) <= 0 or np.dot(R[:, 2], t.ravel()) <= 0:
                continue
            reproj = cv.projectPoints(obj, r, t, K, D)[0][:, 0]
            error = np.linalg.norm(reproj - img, axis=1)
            rms = float(np.sqrt(np.mean(error**2)))
            if not np.isfinite(rms):
                continue
            cost = rms
            if previous is not None:
                change = np.linalg.norm(R[:, 2] - cv.Rodrigues(previous.r)[0][:, 2])
                cost += min(1.15, 1.65 * change)
            candidates.append((cost, rms, error, r, t, R))
        if not candidates:
            return obs
        candidates.sort(key=lambda c: c[0])
        _, rms, error, r, t, R = candidates[0]
        if max(error) > 1.4 * tol:
            if used.sum() <= 5:
                return obs
            used[np.flatnonzero(used)[error.argmax()]] = False
            continue
        if rms > tol:
            return obs
        ambiguous = any(
            abs(alt[1] - rms) < 0.35 and np.linalg.norm(alt[-1][:, 2] - R[:, 2]) > 0.15
            for alt in candidates[1:]
        )
        outline = cv.projectPoints(camera.xyz(OUTLINE), r, t, K, D)[0][:, 0]
        axes = camera.span[0] * np.float64([[0, 0, 0], [0.31, 0, 0], [0, 0.31, 0], [0, 0, -0.52]])
        axis = cv.projectPoints(axes, r, t, K, D)[0][:, 0]
        # Camera x right, y down, z forward. The outward panel normal is -R[:,2].
        nx, ny, nz = -R[:, 2]
        angles = np.degrees(
            [np.arctan2(nx, -nz), np.arctan2(-ny, np.hypot(nx, nz)), np.arctan2(R[1, 0], R[0, 0])]
        )
        obs.pose = Pose(r, t, rms, outline, axis, angles, ambiguous)
        return obs
    return obs


def fit_observed(obs):
    # Infer a proposal only for subsequent tracking, never use its inferred
    # vertices as LED measurements in the current PnP solve.
    if obs is None or not sufficient(obs.used):
        return None
    H, _ = cv.findHomography(GRID[obs.used], obs.uv[obs.used], 0)
    if H is None:
        return None
    q = project(H, OUTLINE)
    if not np.isfinite(q).all() or not cv.isContourConvex(q):
        return None
    return q


class PoseEngine:
    def __init__(self, camera):
        self.camera = camera
        self.previous = {}
        self.gray = None
        self.pending = {}

    def confirm(self, track_id, obs, previous):
        """A large change needs a second current observation, not a guessed normal."""

        def distance(a, b):
            return np.linalg.norm(cv.Rodrigues(a.r)[0][:, 2] - cv.Rodrigues(b.r)[0][:, 2])

        candidate = obs.pose
        tentative = self.pending.pop(track_id, None)
        if previous is None or distance(candidate, previous) <= 0.30:
            return candidate
        if tentative is not None and distance(candidate, tentative) < 0.20:
            return candidate
        self.pending[track_id] = candidate
        obs.pending = True
        obs.pose = None
        return previous

    def observe(self, frame, quad, team, previous):
        uv, valid = measure(frame, quad, team)
        try:
            return solve(self.camera, uv, valid, previous)
        except cv.error:
            return Observation(uv, valid, valid.copy(), None)

    def step(self, frame, tracks):
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        updated = {}
        for t in tracks:
            t.observation = None
            previous, prior = self.previous.get(t.id, (None, None))
            obs = None
            if not t.missing or t.flow:
                obs = self.observe(frame, t.quad if t.flow else t.last.quad, t.last.team, previous)
            uncertain = (
                obs is None
                or not obs.pose
                or obs.used.sum() < 9
                or t.flow
                or (t.digit == 4 and t.last.four_score < 0.84)
            )
            if uncertain and prior is not None and t.digit == 4:
                hint = transport(self.gray, gray, prior)
                if hint is not None:
                    match = verify(frame, hint, t.last.team)
                    if match > 0.53:
                        alternative = self.observe(frame, hint, t.last.team, previous)
                        q = fit_observed(alternative)
                        if (
                            alternative.pose
                            and alternative.used.sum() >= 6
                            and q is not None
                            and 0.68 < cv.contourArea(q) / cv.contourArea(hint) < 1.45
                            and (
                                obs is None
                                or not obs.pose
                                or alternative.used.sum() > obs.used.sum()
                                or (
                                    alternative.used.sum() == obs.used.sum()
                                    and alternative.pose.rms < obs.pose.rms
                                )
                            )
                        ):
                            obs = alternative
                            obs.recovered = True
                            t.quad = q.copy()
                            t.velocity = 0.6 * t.velocity + 0.4 * (q - prior).mean(0)
                            t.last = Detection(
                                t.last.team, Reading(q, 4, match), None, match, match
                            )
                            t.local = True
                            if t.missing and not t.flow:
                                t.hits += 1
                                t.history.append(t.center)
                            elif t.history:
                                t.history[-1] = t.center
                            t.missing = 0
                            t.flow = False
                            t.leds = None
            t.observation = obs
            if obs is not None and obs.pose is not None:
                q = fit_observed(obs)
                if q is not None:
                    updated[t.id] = (self.confirm(t.id, obs, previous), q)
            elif prior is not None and t.missing <= 2:
                # Short gap, no public pose until current-frame evidence returns.
                updated[t.id] = (None, t.quad.copy())
        self.pending = {
            k: v for k, v in self.pending.items() if k in updated and updated[k][0] is not None
        }
        self.previous = updated
        self.gray = gray
