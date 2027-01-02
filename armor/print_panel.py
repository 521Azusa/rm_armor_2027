"""Recover a printed dot panel from the paper-to-black border, independent of red connectivity."""
import numpy as np
import cv2 as cv
from .geometry import (
    PRINT_DIGITS,
    intersect,
    dot_scores,
    dot_template,
    orient_print,
    fit_border,
    refine_dots,
)
from .synthetic import UNIT


def long_sides(c, q):
    # Ignore chamfered corners when extrapolating the sides of the dark backing.
    H = cv.getPerspectiveTransform(q, UNIT)
    coords = cv.perspectiveTransform(c.astype("f"), H).reshape(-1, 2)
    lines = []
    for i in range(4):
        x, y = coords.T
        points = coords[(x > 0.14) & (x < 0.86) & (np.abs(y) < 0.22)]
        if len(points) < 5:
            return q
        vx, vy, u, v = cv.fitLine(points, cv.DIST_L2, 0, 0.01, 0.01).ravel()
        if abs(vx) < 0.91:
            return q
        slope = vy / vx
        intercept = v - slope * u
        if abs(intercept) > 0.21 or abs(intercept + slope) > 0.21:
            return q
        lines.append(
            [
                [-slope, 1, -intercept],
                [-1, -slope, 1 - intercept],
                [slope, -1, 1 - slope - intercept],
                [1, slope, -slope - intercept],
            ][i]
        )
        coords = np.column_stack([y, 1 - x])
    p = intersect(np.float32(lines))
    return cv.perspectiveTransform(p[None], cv.getPerspectiveTransform(UNIT, q))[0]


def backing(mask, minimum):
    h, w = mask.shape
    for c in cv.findContours(mask, cv.RETR_LIST, cv.CHAIN_APPROX_NONE)[0]:
        x, y, bw, bh = cv.boundingRect(c)
        if min(bw, bh) < max(minimum, 24) or not 0.35 < bw / bh < 2.3 or bw * bh > 0.97 * h * w:
            continue
        if cv.contourArea(c) < 0.44 * bw * bh:
            continue
        hull = cv.convexHull(c)
        poly = cv.approxPolyDP(hull, 0.048 * cv.arcLength(hull, True), True)
        if len(poly) != 4:
            continue
        q = poly.reshape(4, 2).astype("f")
        if cv.contourArea(q, oriented=True) < 0:
            q = q[::-1].copy()
        q = np.roll(q, -np.argmin(q[:, 1] + np.roll(q[:, 1], -1)), axis=0)
        lengths = np.linalg.norm(q - np.roll(q, 1, axis=0), axis=1)
        if min(lengths) < 0.25 * max(lengths):
            continue
        yield c, q


def print_quad(c, q, channel, green, diff, scales):
    # A light core can have less colour than its halo. Use the intensity of
    # the team channel directly for refinement, then verify colour separately.
    shell = long_sides(c, q)
    if not cv.isContourConvex(shell):
        return
    H = cv.getPerspectiveTransform(UNIT, shell)
    for scale in scales:
        inner = cv.perspectiveTransform((0.5 + (UNIT - 0.5) * scale)[None], H)[0]
        strength, shift = orient_print(channel, inner, 0.48)
        if strength < 0.42:
            continue
        fit = fit_border(channel, np.roll(inner, shift, axis=0))
        if max(dot_scores(channel, fit).values()) < 0.66:
            continue
        fit = refine_dots(channel, green, fit)
        scores = dot_scores(channel, fit)
        digit = max(scores, key=scores.get)
        value = scores[digit]
        if value < 0.68 or abs(scores[4] - scores[7]) < 0.08:
            continue
        to_tile = cv.getPerspectiveTransform(fit, UNIT * 64 + 12)
        hue = cv.warpPerspective(diff, to_tile, (89, 89))
        tile = cv.warpPerspective(channel, to_tile, (89, 89))
        edge = np.stack([np.rot90(tile, k)[9:16, 21:68].max(0) for k in range(4)])
        base = np.percentile(tile[20:69, 20:69], 22)
        if (
            np.percentile(hue[18:71, 18:71], 93) < 20
            or np.count_nonzero(edge.mean(1) > base + 14) < 3
        ):
            continue
        if np.percentile(tile[20:69, 20:69], 93) - base < 30:
            continue
        if not cv.isContourConvex(fit):
            continue
        return fit, scores


def recover_prints(channel, green, other, minimum, known=()):
    """Check all remaining print candidates, including a weak second plate."""
    covered = list(known)
    diff = cv.subtract(channel, cv.addWeighted(other, 0.5, green, 0.5, 0))
    # Skip further contour scans if all colored pixels belong to known boards.
    residual = cv.compare(diff, 24, cv.CMP_GT)
    for q in covered:
        centre = q.mean(0)
        cv.fillConvexPoly(residual, np.rint(centre + 1.15 * (q - centre)).astype("i"), 0)
    if cv.countNonZero(residual) < 55:
        return
    for plane, level, scales in (
        (channel, 148, (0.93, 1.06)),
        (green, 140, (0.8,)),
        (diff, 20, (0.93, 1.06)),
        (channel, 185, (0.93, 1.06)),
    ):
        mask = cv.threshold(plane, level, 255, cv.THRESH_BINARY)[1]
        if plane is not green:
            mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((5, 5), "uint8"))
        for c, q in backing(mask, minimum):
            if covered and any(
                cv.pointPolygonTest(k, tuple(q.mean(0)), False) >= 0 for k in covered
            ):
                continue
            x, y, w, h = cv.boundingRect(q)
            if (
                cv.countNonZero(cv.compare(diff[y : y + h, x : x + w], 20, cv.CMP_GT))
                < w * h * 0.045
            ):
                continue
            candidate = print_quad(c, q, channel, green, diff, scales)
            if candidate is not None:
                covered.append(candidate[0])
                yield candidate


def recover_print(channel, green, other, minimum, digit=4):
    """Compatibility helper for callers looking for a single printed digit."""
    for q, scores in recover_prints(channel, green, other, minimum):
        if max(scores, key=scores.get) == digit:
            return q, scores[digit]


def local_templates(digit):
    # Blur the dot pattern at approximately the pitch of the distant print.
    glyph = dot_template(digit)
    glyph[0, 1:-1] = glyph[-1, 1:-1] = 0.8
    glyph[1:-1, 0] = glyph[1:-1, -1] = 0.8
    bank = []
    for width in (72, 64, 80):
        height = round(width * 16 / 18)
        pattern = cv.resize(glyph, (width, height), interpolation=cv.INTER_LINEAR)
        pattern = cv.GaussianBlur(pattern, (5, 5), 1.05)
        bank.append(pattern)
    return bank


BANK = {d: local_templates(d) for d in PRINT_DIGITS}


def recheck(frame, predicted, team, digit=4):
    """Search near an existing print track. Return no measurement without visual support."""
    if not cv.isContourConvex(predicted) or cv.contourArea(predicted) < 400:
        return
    # The template contains both numeral and border. Its actual size is allowed
    # to change by one step in either direction between adjacent frames.
    H = cv.getPerspectiveTransform(UNIT * np.float32([68, 60]) + np.float32([30, 30]), predicted)
    tile = cv.warpPerspective(frame, H, (129, 121), flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP)
    b, g, r = cv.split(tile)
    channel, other = (r, b) if team == "red" else (b, r)
    image = cv.GaussianBlur(channel, (5, 5), 1.15).astype("f")
    best = 0.53
    q = None
    for pattern in BANK[digit]:
        _, value, _, loc = cv.minMaxLoc(cv.matchTemplate(image, pattern, cv.TM_CCOEFF_NORMED))
        if value > best:
            best = value
            wh = np.float32(pattern.shape[::-1])
            half_pitch = wh / np.float32([36, 32])
            q = np.float32(loc) + half_pitch - 0.5 + UNIT * (wh - 2 * half_pitch)
    if q is None:
        return
    fit = fit_border(channel, q)
    scores = dot_scores(channel, fit)
    score = scores[digit]
    if score < 0.71 or score - max(v for k, v in scores.items() if k != digit) < 0.08:
        return
    M = cv.getPerspectiveTransform(fit, UNIT * 64 + 12)
    diff = cv.subtract(channel, cv.addWeighted(other, 0.5, g, 0.5, 0))
    hue = cv.warpPerspective(diff, M, (89, 89))
    if np.percentile(hue[19:70, 19:70], 93) < 20:
        return
    panel = cv.warpPerspective(channel, M, (89, 89))
    inside = panel[20:69, 20:69]
    base, lit = np.percentile(inside, [22, 93])
    if lit - base < 32:
        return
    sides = np.stack([np.rot90(panel, k)[9:16, 21:68].max(0) for k in range(4)])
    if np.count_nonzero(sides.mean(1) > base + 14) < 3:
        return
    result = cv.perspectiveTransform(fit[None], H)[0]
    area = cv.contourArea(result) / cv.contourArea(predicted)
    if 0.60 < area < 1.55 and cv.isContourConvex(result):
        return result, score
