"""Shared colour proposals, separate photometric and learned region estimators."""
from dataclasses import dataclass
from pathlib import Path
import cv2 as cv
import numpy as np
from .synthetic import UNIT, panel
from .print_panel import recover_prints
from .geometry import PRINT_DIGITS, fit_border, dot_scores, orient_print, refine_dots

MODEL = Path(__file__).resolve().parents[1] / "models/panel.onnx"
CORNERS = UNIT * 32 + 8


@dataclass
class Reading:
    quad: np.ndarray
    digit: int | None
    score: float


@dataclass
class Detection:
    team: str
    edge: Reading
    net: Reading | None
    quality: float
    four_score: float = 0.0
    seven_score: float = 0.0

    def score_for(self, digit):
        if digit == 4:
            return self.four_score
        if digit == 7:
            return self.seven_score
        return 0.0

    @classmethod
    def local_print(cls, team, quad, digit, score):
        return cls(
            team,
            Reading(quad, digit, score),
            None,
            0.85 * score,
            score if digit == 4 else 0.0,
            score if digit == 7 else 0.0,
        )

    @property
    def quad(self):
        # The network confidence is a class probability, not a keypoint uncertainty.
        # Use the fitted LED lines for localisation, retaining raw model output for inspection.
        return self.edge.quad

    @property
    def digit(self):
        if (
            max(self.four_score, self.seven_score) >= 0.75
            and abs(self.four_score - self.seven_score) >= 0.08
        ):
            return 4 if self.four_score > self.seven_score else 7
        if (
            self.net is not None
            and self.net.digit is not None
            and (self.net.score >= 0.82 or self.edge.digit is None)
        ):
            return self.net.digit
        return self.edge.digit


def transform(points, matrix):
    return cv.perspectiveTransform(points[None].astype("f"), matrix)[0]


def ordered(q):
    q = q.reshape(4, 2).astype("f")
    v = q - q.mean(axis=0)
    q = q[np.argsort(np.arctan2(v[:, 1], v[:, 0]))]
    return np.roll(q, -np.argmin(q[:, 1] + np.roll(q[:, 1], -1)), axis=0)


def proposals(mask, min_side):
    contours = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
    for c in contours:
        x, y, w, h = cv.boundingRect(c)
        if min(w, h) < min_side or not 0.31 < w / h < 2.35:
            continue
        hull = cv.convexHull(c)
        if cv.contourArea(hull) < 0.48 * w * h or cv.contourArea(c) < 0.18 * w * h:
            continue
        perimeter = cv.arcLength(hull, True)
        for eps in (0.028, 0.045, 0.068):
            poly = cv.approxPolyDP(hull, eps * perimeter, True)
            if len(poly) <= 4:
                break
        if len(poly) != 4:
            poly = cv.boxPoints(cv.minAreaRect(hull))
        q = ordered(poly)
        lengths = np.linalg.norm(np.roll(q, -1, axis=0) - q, axis=1)
        ratios = lengths[:2] / np.maximum(1, lengths[2:])
        if (
            min(lengths) < min_side * 0.55
            or min(ratios) < 0.52
            or max(ratios) > 1.92
            or not 0.23 < lengths[::2].sum() / lengths[1::2].sum() < 2.15
        ):
            continue
        yield q


# Sample four sides in clockwise orientation. Each strip is [normal, tangent].
X = np.arange(13, 36, dtype="f")
T = (X - 24) / 16
DESIGN = np.stack((np.ones_like(T), T), axis=1)
PINV = np.linalg.pinv(DESIGN)


def refine(roi):
    strips = np.stack([np.rot90(roi, k)[4:15, 13:36] for k in range(4)]).astype("f")
    # A local centre of mass is less sensitive to LED gaps than a binary edge.
    penalty = np.float32([0.6, 0.75, 0.9, 1, 1, 1, 0.91, 0.73, 0.54, 0.38, 0.23])
    idx = (strips * penalty[None, :, None]).argmax(1)
    weights = np.maximum(strips - strips.min(1, keepdims=True), 0) ** 2
    normal = np.arange(11, dtype="f")[None, :, None]
    weights *= np.abs(normal - idx[:, None]) <= 2
    offsets = (weights * normal).sum(1) / (weights.sum(1) + 1e-4) - 4
    fit = offsets @ PINV.T
    residual = np.abs(offsets - fit @ DESIGN.T)
    consistent = residual < 1.7
    fit += ((offsets - fit @ DESIGN.T) * consistent) @ PINV.T
    # rot90 uses 47-x, so the right and bottom strips have a different origin.
    fit[1:3, 0] += 1
    start, end = fit[:, 0] - fit[:, 1], fit[:, 0] + fit[:, 1]
    q = CORNERS + np.float32(
        [[end[3], start[0]], [-start[1], end[0]], [-end[1], -start[2]], [start[3], -end[2]]]
    )
    return q, consistent.mean()


def feature(roi):
    a = roi[12:37, 12:37].astype("f")
    a = cv.GaussianBlur(a, (3, 3), 0.65)
    a -= a.mean()
    return a.ravel() / (np.linalg.norm(a) + 1e-6)


def solid_spot(inside, dark, bright):
    # A circular status LED inside a bright frame can resemble a blurred numeral.
    binary = cv.compare(inside, float(dark + 0.52 * (bright - dark)), cv.CMP_GT)
    contours = cv.findContours(binary, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
    if len(contours) != 1:
        return False
    c = contours[0]
    _, _, w, h = cv.boundingRect(c)
    circle_area = np.pi * cv.minEnclosingCircle(c)[1] ** 2
    return (
        0.84 < w / h < 1.19
        and circle_area > 30
        and cv.countNonZero(binary) > circle_area * 0.90
        and cv.contourArea(c) > circle_area * 0.80
    )


def make_templates():
    templates = []
    for digit in range(10):
        for style in range(5):
            for width in [0.23, 0.31, 0.4] if digit == 1 else [0.40, 0.5, 0.6]:
                for height in [0.65, 0.77]:
                    for sigma in [0.6, 1.6]:
                        p = panel(digit, style, width, height, 5, 3)
                        p = cv.resize(p, (49, 49), interpolation=cv.INTER_AREA)[:48, :48]
                        templates.append(feature(cv.GaussianBlur(p, (0, 0), sigma)))
    return np.stack(templates)


def suppress_duplicates(detections):
    """Prefer a complete dot grid over a nested contour of the same panel."""

    def rank(d):
        return (d.score_for(d.digit) >= 0.68, d.quality)

    kept = []
    for d in sorted(detections, key=rank, reverse=True):
        for prev in kept:
            if prev.team != d.team:
                continue
            area = min(cv.contourArea(prev.quad), cv.contourArea(d.quad))
            overlap, _ = cv.intersectConvexConvex(prev.quad.astype("f"), d.quad.astype("f"))
            if area > 0 and overlap > 0.66 * area:
                break
        else:
            kept.append(d)
    return sorted(kept, key=lambda d: -d.quality)


class Detector:
    def __init__(self, threshold=58, min_side=11, team="both", model=MODEL):
        self.threshold = threshold
        self.min_side = min_side
        self.team = team
        self.templates = make_templates()
        self.net = cv.dnn.readNetFromONNX(str(model)) if model else None

    def estimate(self, score, q, team, channel, green, faint=False):
        H = cv.getPerspectiveTransform(q, CORNERS)
        initial = cv.warpPerspective(score, H, (48, 48))
        if faint:
            # Reject near-uniform background fragments before line fitting.
            inner = initial[12:37, 12:37]
            if int(inner.max()) - int(inner.min()) < 17 or inner.std() < 7:
                return
            if max(dot_scores(score, q).values()) < 0.15:
                return
        loc, consistency = refine(initial)
        if consistency < 0.65 or not cv.isContourConvex(loc):
            return
        back = cv.getPerspectiveTransform(CORNERS, q)
        corners = transform(loc, back)
        H = cv.getPerspectiveTransform(corners, CORNERS)
        roi = cv.warpPerspective(score, H, (48, 48))
        if faint:
            roi = cv.convertScaleAbs(roi, alpha=min(4.0, 185 / max(1, float(roi.max()))))
        # All four sides must be illuminated, with a darker interior and a glyph.
        sides = np.stack([np.rot90(roi, k)[6:11, 13:36].max(0) for k in range(4)])
        inside = roi[12:37, 12:37]
        dark, bright = np.percentile(inside, [18, 94])
        level = sides.mean(1)
        if (
            level.min() < max(48, level.max() * 0.38)
            or dark > level.mean() * 0.78
            or bright - dark < 36
            or bright < level.mean() * 0.61
            or (sides > max(38, level.mean() * 0.43)).mean(1).min() < 0.62
        ):
            return
        if solid_spot(inside, dark, bright):
            return
        corners = fit_border(score, corners)
        _, shift = orient_print(score, corners)
        if shift:
            corners = np.roll(corners, shift, axis=0)
            q = np.roll(q, shift, axis=0)
            back = cv.getPerspectiveTransform(CORNERS, q)
            initial = cv.warpPerspective(score, cv.getPerspectiveTransform(q, CORNERS), (48, 48))
        corners = refine_dots(channel, green, corners)
        roi = cv.warpPerspective(score, cv.getPerspectiveTransform(corners, CORNERS), (48, 48))
        scores = dot_scores(score, corners)
        winner = max(scores, key=scores.get)
        evidence = scores[winner] if abs(scores[4] - scores[7]) >= 0.08 else 0.0
        if faint and evidence < 0.63:
            return
        sims = np.einsum("ij,j->i", self.templates, feature(roi)).reshape(10, -1).max(1)
        if evidence > 0.65:
            sims[winner] = max(sims[winner], evidence)
        d = int(sims.argmax())
        match = float(sims[d])
        edge = Reading(corners, d if match > 0.49 else None, match)
        neural = None
        if self.net is not None:
            self.net.setInput(initial[None, None].astype("f") / max(1, float(initial.max())))
            pred = self.net.forward().ravel()
            probs = np.exp(pred[:11] - pred[:11].max())
            probs /= probs.sum()
            number = int(probs.argmax())
            conf = float(probs[number])
            predicted = CORNERS + np.clip(pred[11:].reshape(4, 2), -5, 5)
            neural = Reading(
                transform(predicted, back), number if number != 10 and conf > 0.60 else None, conf
            )
            if number == 10 and conf > 0.92 and match < 0.56:
                return
        # Allow a clearly framed unrecognised symbol without forcing a number.
        if match < 0.22 and (neural is None or neural.digit is None):
            return
        quality = 0.35 * consistency + 0.35 * max(0, match) + 0.3 * min(1, level.min() / 190)
        return Detection(team, edge, neural, float(quality), scores[4], scores[7])

    def __call__(self, frame):
        b, g, r = cv.split(frame)
        found = []
        for team, channel, other in [("red", r, b), ("blue", b, r)]:
            if self.team not in ("both", team):
                continue
            diff = cv.subtract(channel, other)
            # Suppress yellow and green background objects, retain cyan-blue LEDs.
            excess = cv.subtract(g, channel)
            diff = cv.subtract(diff, cv.add(excess, excess))
            score = cv.addWeighted(diff, 0.58, channel, 0.42, 0)
            mask = cv.bitwise_and(
                cv.compare(diff, self.threshold, cv.CMP_GE),
                cv.compare(channel, min(105, self.threshold + 47), cv.CMP_GE),
            )
            mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((3, 3), "uint8"))
            for q in proposals(mask, self.min_side):
                result = self.estimate(score, q, team, channel, g)
                if result:
                    found.append(result)
            # A printed board can lose chroma after blur and auto-exposure.
            # Require a match to the measured dot arrangement for weak proposals.
            if cv.countNonZero(diff) > 0:
                weak = cv.bitwise_and(
                    cv.compare(diff, max(12, round(self.threshold * 0.28)), cv.CMP_GE),
                    cv.compare(channel, 27, cv.CMP_GE),
                )
                if cv.countNonZero(weak) < self.min_side * 2:
                    continue
                weak = cv.morphologyEx(weak, cv.MORPH_CLOSE, np.ones((5, 5), "uint8"))
                for q in proposals(weak, self.min_side):
                    if any(
                        v.team == team and cv.pointPolygonTest(v.quad, tuple(q.mean(0)), False) >= 0
                        for v in found
                    ):
                        continue
                    result = self.estimate(score, q, team, channel, g, True)
                    if result and result.digit in PRINT_DIGITS:
                        found.append(result)
            verified = [v for v in found if v.team == team and v.score_for(v.digit) > 0.68]
            if not set(PRINT_DIGITS).issubset({v.digit for v in verified}):
                for quad, scores in recover_prints(
                    channel, g, other, self.min_side, [v.quad for v in verified]
                ):
                    digit = max(scores, key=scores.get)
                    match = scores[digit]
                    found.append(
                        Detection(
                            team,
                            Reading(quad, digit, match),
                            None,
                            0.9 * match,
                            scores[4],
                            scores[7],
                        )
                    )
        return suppress_duplicates(found)
