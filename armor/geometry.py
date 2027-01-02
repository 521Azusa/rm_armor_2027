"""Fit the four long LED runs, excluding chamfers and rejecting outliers."""
import cv2 as cv
import numpy as np
from .synthetic import UNIT

# An odd canvas keeps all four rotations symmetric about the centre pixel.
CANONICAL = UNIT * 96 + 16
ALONG = np.arange(-34, 35, dtype="f") / 48
DESIGN = np.column_stack((np.ones_like(ALONG), ALONG))
NORMAL = np.arange(-8, 9, dtype="f")[None, :, None]


def intersect(lines):
    p = np.cross(np.roll(lines, 1, axis=0), lines)
    return (p[:, :2] / p[:, 2:]).astype("f")


def fit_border(score, initial):
    """Map robust line intersections back to the original, unscaled image."""
    H = cv.getPerspectiveTransform(CANONICAL, initial)
    tile = cv.warpPerspective(score, H, (129, 129), flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP)
    tile = cv.GaussianBlur(tile, (5, 5), 0.9)
    strips = np.stack([np.rot90(tile, k)[8:25, 30:99] for k in range(4)]).astype("f")
    contrast = np.maximum(strips - strips.min(axis=1, keepdims=True), 0)
    peak = np.argmax(contrast * np.exp(-0.5 * (NORMAL / 5) ** 2), axis=1) - 8
    weights = contrast**1.6 * (np.abs(NORMAL - peak[:, None]) <= 3)
    offset = (NORMAL * weights).sum(1) / (weights.sum(1) + 1e-5)
    signal = contrast.max(axis=1)
    support = np.clip((signal - 10) / 65, 0, 1)
    w = support
    for limit in (3.0, 1.6, 1.1):
        system = DESIGN.T @ (w[:, :, None] * DESIGN)
        rhs = (w * offset) @ DESIGN
        line = np.linalg.solve(system + np.eye(2) * 1e-5, rhs[..., None])[..., 0]
        err = offset - line @ DESIGN.T
        w = support / (1 + (err / limit) ** 2)
    if (
        np.mean((np.abs(err) < 2.2) & (signal > 17), axis=1).min() < 0.46
        or np.max(np.abs(line[:, 0]) + np.abs(line[:, 1])) > 9
    ):
        return initial
    # Top, right, bottom, left in homogeneous coordinates relative to tile centre.
    c = 48 - line[:, 0]
    m = line[:, 1] / 48
    lines = np.array([[-m[0], 1, c[0]], [-1, -m[1], c[1]], [m[2], -1, c[2]], [1, m[3], c[3]]])
    points = intersect(lines) + 64
    q = cv.perspectiveTransform(points[None], H)[0]
    if not cv.isContourConvex(q) or cv.contourArea(q) < 0.63 * cv.contourArea(initial):
        return initial
    return q


def projected_center(quad):
    # Opposite diagonals meet at the projection of the panel's physical centre.
    a, b, c, d = quad
    u, v = c - a, d - b
    den = u[0] * v[1] - u[1] * v[0]
    if abs(den) < 1e-5:
        return quad.mean(0)
    return a + u * ((b[0] - a[0]) * v[1] - (b[1] - a[1]) * v[0]) / den


PRINT_DIGITS = (4, 7)


def dot_template(digit=4):
    """Panel inferred from the supplied print. Rows/columns include the border."""
    grid = np.zeros((16, 18), "f")
    grid[2:14, 10:13] = 1
    if digit == 7:
        # Eight dots across for three rows, then three columns down the right.
        grid[2:5, 5:13] = 1
        return grid
    if digit != 4:
        raise ValueError(f"No dot template for {digit}")
    grid[2, 10] = 0
    for row in range(3, 10):
        grid[row, 13 - row : 15 - row] = 1
    grid[10:12, 4:14] = 1
    return grid


def _template_vector(digit):
    pattern = dot_template(digit)[1:-1, 1:-1]
    pattern -= pattern.mean()
    return (pattern / np.linalg.norm(pattern)).ravel()


_PATTERNS = np.stack([_template_vector(d) for d in PRINT_DIGITS])


def dot_scores(score, quad):
    # Accumulate over each cell, including a pale or clipped LED core.
    h = cv.getPerspectiveTransform(UNIT * np.float32([17, 15]) * 6 + 3, quad)
    tile = cv.warpPerspective(score, h, (108, 96), flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP)
    cells = tile.reshape(16, 6, 18, 6).mean((1, 3))
    inner = cells[1:-1, 1:-1]
    inner = inner - inner.mean()
    values = _PATTERNS @ inner.ravel() / (np.linalg.norm(inner) + 1e-5)
    scores = dict(zip(PRINT_DIGITS, map(float, values)))
    # A 3 can share the top and right strokes. The 7 has a dark lower-left
    # region, including the rows where a 3 or 4 would have a crossbar.
    if scores[7] > 0.40:
        top = cells[2:5, 5:9].mean()
        bottom = cells[10:14, 5:9].mean()
        if top - bottom < 0.90 * np.std(inner):
            scores[7] = 0.0
    return scores


def dot_evidence(score, quad, digit=4):
    return dot_scores(score, quad)[digit]


def orient_print(score, quad, threshold=0.78):
    """The same orientation must explain the border and the digit inside it."""
    best = max(dot_scores(score, quad).values())
    shift = 0
    if best < 0.68:
        for k in (1, 2, 3):
            value = max(dot_scores(score, np.roll(quad, k, axis=0)).values())
            if value >= threshold and value > best:
                best, shift = value, k
    return best, shift


def refine_dots(channel, green, quad):
    """Find bright cores on long sides of an 18-by-16 print and fit their centrelines."""
    if np.min(np.linalg.norm(quad - np.roll(quad, 1, axis=0), axis=1)) < 76:
        return quad
    outer = UNIT * np.float32([204, 180]) + 12
    H = cv.getPerspectiveTransform(outer, quad)

    def crop(plane):
        return cv.warpPerspective(plane, H, (229, 205), flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP)

    image = cv.addWeighted(crop(channel), 0.45, crop(green), 0.55, 0)
    points = []
    for k in range(4):
        side = np.rot90(image, k)
        strip = side[6:19, 18:-19].astype("f")
        # Require separated peaks at the expected pitch. Continuous light strips
        # stay on the general line fitter.
        n = strip.shape[1] // 12
        cells = strip.reshape(13, n, 12).transpose(1, 0, 2)
        high = cells.max((1, 2))
        valley = cells[:, :, [0, 1, -1]].max(1).mean(1)
        good = (high > 56) & (valley < 0.86 * high)
        if good.sum() < n * 0.53:
            return quad
        weight = np.maximum(cells - 0.63 * high[:, None, None], 0) ** 2
        norm = weight.sum((1, 2)) + 1e-6
        yy = (weight.sum(2) @ np.arange(6, 19)) / norm
        xx = (weight.sum(1) @ np.arange(18, 30)) / norm + 12 * np.arange(n)
        xy = [(xx, yy), (228 - yy, xx), (228 - xx, 204 - yy), (yy, 204 - xx)][k]
        points.append(np.stack(xy, axis=-1)[good].astype("f"))
    lines = []
    for p in points:
        dx, dy, x, y = cv.fitLine(p, cv.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append([-dy, dx, dy * x - dx * y])
    corners = intersect(np.array(lines))
    if not np.all(np.isfinite(corners)) or np.max(np.abs(corners - outer)) > 6:
        return quad
    return cv.perspectiveTransform(corners[None], H)[0]


def chamfer_points(frame, quad):
    """Locate four corner LEDs at the half-pitch positions on the printed panel."""
    # The printed border is chamfered. The intersection itself lies in black paper.
    H = cv.getPerspectiveTransform(UNIT * np.float32([17, 15]), quad.astype("f"))
    centres = UNIT * np.float32([16, 14]) + 0.5
    if np.linalg.norm(quad - np.roll(quad, 1, axis=0), axis=1).min() < 78:
        return None
    grid = np.mgrid[-5:6, -5:6][::-1].transpose(1, 2, 0).astype("f") * 0.085
    uv = grid[None] + centres[:, None, None, :]
    points = cv.perspectiveTransform(uv.reshape(44, 11, 2), H)
    patch = cv.remap(frame, points, None, cv.INTER_LINEAR).reshape(4, 11, 11, 3).astype("f")
    intensity = patch.max(3) * 0.4 + patch[:, :, :, 1] * 0.6
    contrast = intensity.max((1, 2)) - intensity.min((1, 2))
    if contrast.min() < 20:
        return None
    support = np.exp(-np.sum(grid**2, axis=2) / 0.13)
    weights = (
        np.maximum(
            intensity - intensity.min((1, 2))[:, None, None] - 0.45 * contrast[:, None, None], 0
        )
        ** 2
        * support
    )
    located = (points.reshape(4, 11, 11, 2) * weights[..., None]).sum((1, 2)) / weights.sum((1, 2))[
        :, None
    ]
    return located.astype("f")
