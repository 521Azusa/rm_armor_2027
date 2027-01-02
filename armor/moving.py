"""V5.1: camera-frame constant-velocity model, joint updates from visible lamp pixels."""
import cv2 as cv
import numpy as np

from .pose import GRID
from .rotor import DIGITS, OFFSETS, RADIUS_MM, Ring, State


def inverse_spd(matrix):
    # Keep tiny (10 x 10) solves on the calling thread during camera capture.
    ok, result = cv.invert(matrix, flags=cv.DECOMP_CHOLESKY)
    if not ok:
        raise np.linalg.LinAlgError("非正定协方差")
    return result


def basis(pitch, roll):
    """Camera-fixed horizontal axes. Translation must not change the yaw reference."""
    sp, cp = np.sin(pitch), np.cos(pitch)
    sr, cr = np.sin(roll), np.cos(roll)
    return (np.array([sr * cp, cr * cp, sp]), np.array([sr * sp, cr * sp, -cp]),
            np.array([cr, -sr, 0.]))


def moving_ring(x):
    down, front, right = basis(*x[4:6])
    ring = Ring(x[:3], down)
    # Fixed V5 uses the viewing ray to define zero yaw. Here use projected -Z.
    ring.front, ring.right = front, right
    return ring


class MovingRotor:
    """Iterated EKF. State = Cxyz, yaw, axis pitch/roll, Vxyz, yaw rate (mm, rad, s)."""
    def __init__(self, camera, tilt):
        self.camera = camera
        self.tilt = tilt
        self.grid = camera.xyz(GRID)
        self.last = -np.inf
        self.epoch = 0
        self.ring = None
        self.rms = None
        self.velocity = np.zeros(3)
        self.x = None
        self.P = None

    def _seed(self, observations):
        # The local vertical axis tilts outward. Undo the tilt before subtracting R.
        for digit, obs in sorted(observations, key=lambda pair: pair[1].pose.rms):
            if obs.pose.ambiguous:
                continue
            R = cv.Rodrigues(obs.pose.r)[0]
            vertical, inward = R[:, 1], R[:, 2]
            c, s = np.cos(self.tilt), np.sin(self.tilt)
            down = c * vertical + s * inward
            radial = s * vertical - c * inward
            point = obs.pose.t.ravel()
            if down[1] < 0.55 or radial @ point >= 0:
                continue
            pitch = np.arcsin(np.clip(down[2], -1, 1))
            roll = np.arctan2(down[0], down[1])
            _, front, right = basis(pitch, roll)
            angle = np.arctan2(radial @ right, radial @ front)
            yaw = (angle - OFFSETS[DIGITS.index(digit)] + np.pi/2) % np.pi - np.pi/2
            center = point - RADIUS_MM * radial
            if center[2] <= RADIUS_MM + 80:
                continue
            x = np.r_[center, yaw, pitch, roll, np.zeros(4)]
            P = np.diag(np.square([100, 80, 150, .4, .2, .15, 1500, 500, 1500, 8]))
            return x, P
        return None

    def _predict(self, dt):
        F = np.eye(10)
        F[:4, 6:] = dt * np.eye(4)
        # Random acceleration and slow axis drift. Use actual inter-frame time.
        q = np.diag(np.square([1150, 450, 1150, 6.0]))
        Q = np.zeros((10, 10))
        Q[:4, :4] = q * (dt**3 / 3)
        Q[:4, 6:] = Q[6:, :4] = q * (dt**2 / 2)
        Q[6:, 6:] = q * dt
        Q[4:6, 4:6] = np.eye(2) * .005**2 * dt
        return F @ self.x, F @ self.P @ F.T + Q

    def _associate(self, x, observations, age):
        ring = moving_ring(x)
        pts = ring.centers(x[3])
        radial = ring.radial(x[3] + OFFSETS)
        normals = np.cos(self.tilt)*radial - np.sin(self.tilt)*ring.down
        # A single convex car can expose at most one of each opposite pair.
        choices = {}
        gate = min(245., 105. + 1500 * age)
        for digit, obs in observations:
            point = obs.pose.t.ravel()
            for i, d in enumerate(DIGITS):
                if d != digit or normals[i] @ pts[i] >= 0:
                    continue
                distance = np.linalg.norm(point - pts[i])
                if distance > gate:
                    continue
                if not obs.pose.ambiguous:
                    normal = -cv.Rodrigues(obs.pose.r)[0][:, 2]
                    if normal @ normals[i] < .65:
                        continue
                score = distance + obs.pose.rms * 10
                if digit not in choices or score < choices[digit][0]:
                    choices[digit] = (score, i, obs)
        return [(i, obs) for _, i, obs in sorted(choices.values(), key=lambda c: c[0])]

    def _linearize(self, x, matches):
        """Jacobian of distorted pixel positions w.r.t. the six rigid pose variables."""
        ring = moving_ring(x)
        local, pixels = [], []
        for i, obs in matches:
            xyz = ring.board(x[3] + OFFSETS[i], self.grid[obs.used], self.tilt)
            local.append(xyz - ring.center)
            pixels.append(obs.uv[obs.used])
        v = np.vstack(local)
        uv, jac = cv.projectPoints(v, np.zeros(3), ring.center, self.camera.K, self.camera.D)
        delta = np.vstack(pixels) - uv[:, 0]
        # yaw about -down, axis pitch about right, roll about camera -Z.
        axes = np.stack([-ring.down, ring.right, [0., 0., -1.]])
        dxyz = np.cross(axes[None, :, :], v[:, None, :])
        J = jac[:, 3:6].reshape(-1, 2, 3)
        angles = np.einsum("nij,nkj->nik", J, dxyz)
        return delta, np.concatenate((J, angles), axis=2).reshape(-1, 6)

    def _correct(self, prior, covariance, matches):
        # Use the same prior at each iteration; each measured pixel is counted once.
        precision = inverse_spd(covariance)
        x = prior.copy()
        sigma = np.concatenate([np.full(int(o.used.sum()), max(.9, o.pose.rms)) for _, o in matches])
        weights = np.repeat(1 / sigma**2, 2)
        for _ in range(4):
            err, J = self._linearize(x, matches)
            JT = J.T * weights
            info = precision.copy()
            info[:6, :6] += JT @ J
            rhs = precision @ (prior - x)
            rhs[:6] += JT @ err.ravel()
            posterior = inverse_spd(info)
            change = posterior @ rhs
            x += change
            if np.linalg.norm(change[:3]) < .03 and np.linalg.norm(change[3:6]) < 1e-4:
                break
        if (not np.isfinite(x).all() or x[2] < RADIUS_MM + 80 or
                np.cos(x[4])*np.cos(x[5]) < .55 or abs(x[3]-prior[3]) > .75):
            return None
        err, _ = self._linearize(x, matches)
        sq = np.sum(err**2, axis=1)
        k = 0
        for _, obs in matches:
            n = int(obs.used.sum())
            if np.mean(sq[k:k+n]) > max(3.0, 2.5*obs.pose.rms)**2:
                return None
            k += n
        return x, posterior, float(np.sqrt(sq.mean()))

    def step(self, t, observations):
        if not np.isfinite(t) or t <= self.last:
            raise ValueError("采集时间必须严格递增")
        dt, self.last = t - self.last, t
        if self.x is not None and t - self.seen > .18:
            self.x = self.ring = None
            self.velocity = np.zeros(3)
        self.rms = None
        starting = self.x is None
        if starting:
            seed = self._seed(observations)
            if seed is None:
                return None
            prior, covariance = seed
        else:
            prior, covariance = self._predict(dt)
        self.x, self.P = prior, covariance
        accepted = ()
        try:
            matches = self._associate(prior, observations, 0 if starting else t - self.seen)
            # Retry with single plates if the joint fit is inconsistent.
            groups = [matches] + ([[m] for m in matches] if len(matches) > 1 else [])
            for group in groups:
                if not group:
                    break
                result = self._correct(prior, covariance, group)
                if result is not None:
                    self.x, self.P, self.rms = result
                    accepted = tuple(sorted(i for i, _ in group))
                    break
            self.ring = moving_ring(self.x)
        except (ValueError, cv.error, np.linalg.LinAlgError):
            self.x = self.ring = None
            return None
        if starting:
            if not accepted:
                self.x = self.ring = None
                return None
            self.epoch += 1
            self.started, self.hits = t, 0
        if accepted:
            self.seen = t
            self.hits += 1
        self.velocity = self.x[6:9].copy()
        age = t - self.seen
        ready = self.hits >= 3 and self.seen-self.started >= .06 and age <= .10
        return State(self.epoch, self.x[3], self.x[9], accepted, age, ready)
