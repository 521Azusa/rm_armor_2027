"""Find the visible part of a previously seen plate without assuming that its whole outline survives."""
import cv2 as cv
import numpy as np
from .geometry import dot_scores
from .synthetic import UNIT


def transport(prev, current, q):
    if prev is None or current.shape != prev.shape:
        return None
    h, w = current.shape
    x, y, bw, bh = cv.boundingRect(q)
    x0, y0 = max(x, 0), max(y, 0)
    patch = prev[y0 : min(h, y + bh), x0 : min(w, x + bw)]
    if min(patch.shape) < 15:
        return None
    mask = np.zeros_like(patch)
    cv.fillConvexPoly(mask, np.rint(q - [x0, y0]).astype("i"), 255)
    pts = cv.goodFeaturesToTrack(patch, 65, 0.009, max(2, min(bw, bh) / 16), mask=mask)
    if pts is None or len(pts) < 7:
        return None
    pts += np.float32([x0, y0])
    cfg = dict(
        winSize=(17, 17),
        maxLevel=3,
        criteria=(cv.TERM_CRITERIA_COUNT | cv.TERM_CRITERIA_EPS, 18, 0.02),
    )
    dst, ok, _ = cv.calcOpticalFlowPyrLK(prev, current, pts, None, **cfg)
    back, ok2, _ = cv.calcOpticalFlowPyrLK(current, prev, dst, None, **cfg)
    good = (ok[:, 0] * ok2[:, 0] > 0) & (np.linalg.norm(back - pts, axis=2)[:, 0] < 1.4)
    if good.sum() < 7:
        return None
    matrix, mask = cv.estimateAffine2D(
        pts[good], dst[good], ransacReprojThreshold=max(1.5, 0.018 * min(bw, bh))
    )
    if matrix is None or mask.sum() < max(6, 0.52 * good.sum()):
        return None
    s = np.linalg.svd(matrix[:, :2], compute_uv=False)
    if s[0] > 1.33 or s[1] < 0.74 or np.linalg.det(matrix[:, :2]) < 0:
        return None
    result = cv.transform(q[None], matrix)[0]
    if np.linalg.norm((result - q).mean(0)) > max(bh, bw):
        return None
    return result


def verify(frame, q, team, digit):
    # A support check in the central numeral protects against background drift.
    tile = cv.warpPerspective(frame, cv.getPerspectiveTransform(q, UNIT * 80 + 10), (101, 101))
    b, g, r = cv.split(tile)
    channel, other = (r, b) if team == "red" else (b, r)
    active = cv.subtract(channel, other)[20:81, 20:81]
    if np.percentile(active, 94) < 19:
        return 0.0
    scores = dot_scores(channel, UNIT * 80 + 10)
    if scores[digit] < max(scores.values()):
        return 0.0
    return scores[digit]
