"""Short-gap optical tracks. Never treat extrapolation as a measurement."""
import cv2 as cv
import numpy as np
from .synthetic import UNIT


def follow(previous, current, frame, quad, team):
    if previous is None or previous.shape != current.shape:
        return
    height, width = current.shape
    x, y, w, h = cv.boundingRect(quad)
    if min(w, h) < 15 or x < 0 or y < 0 or x + w > width or y + h > height:
        return
    mask = np.zeros((h, w), "uint8")
    cv.fillConvexPoly(mask, np.rint(quad - [x, y]).astype("i"), 255)
    src = cv.goodFeaturesToTrack(
        previous[y : y + h, x : x + w], 48, 0.015, max(2, min(w, h) / 14), mask=mask
    )
    if src is None or len(src) < 6:
        return
    src += np.float32([x, y])
    params = dict(
        winSize=(19, 19),
        maxLevel=3,
        criteria=(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 15, 0.025),
    )
    dst, ok, _ = cv.calcOpticalFlowPyrLK(previous, current, src, None, **params)
    back, ok2, _ = cv.calcOpticalFlowPyrLK(current, previous, dst, None, **params)
    valid = (ok[:, 0] * ok2[:, 0] > 0) & (np.linalg.norm(back - src, axis=2)[:, 0] < 1.3)
    if valid.sum() < 6:
        return
    matrix, inside = cv.estimateAffinePartial2D(
        src[valid], dst[valid], method=cv.RANSAC, ransacReprojThreshold=max(1.8, min(w, h) * 0.025)
    )
    if (
        matrix is None
        or inside.sum() < max(5, valid.sum() * 0.65)
        or not 0.78 < np.linalg.norm(matrix[0, :2]) < 1.25
    ):
        return
    q = cv.transform(quad[None], matrix)[0]
    if not np.isfinite(q).all() or np.linalg.norm(q.mean(0) - quad.mean(0)) > max(w, h) * 1.5:
        return
    # A textured background alone must not maintain an occluded panel.
    tile = cv.warpPerspective(frame, cv.getPerspectiveTransform(q, UNIT * 48 + 8), (65, 65))
    b, g, r = cv.split(tile)
    diff = cv.subtract(r, b) if team == "red" else cv.subtract(b, r)
    sides = np.stack([np.rot90(diff, k)[5:12, 14:51].max(0) for k in range(4)])
    if np.count_nonzero((sides > 14).mean(1) > 0.42) < 3:
        return
    return q
