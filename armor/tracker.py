"""Constant velocity tracking with gated assignment and fading number votes."""
from dataclasses import dataclass, field
from collections import deque
import numpy as np
import cv2 as cv
from .flow import follow
from .geometry import PRINT_DIGITS, projected_center, chamfer_points, dot_scores
from scipy.optimize import linear_sum_assignment
from .detect import Detection
from .print_panel import recheck


@dataclass
class Track:
    id: int
    last: Detection
    quad: np.ndarray
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2, "f"))
    history: deque = field(default_factory=lambda: deque(maxlen=35))
    votes: np.ndarray = field(default_factory=lambda: np.zeros(10, "f"))
    missing: int = 0
    hits: int = 0
    flow: bool = False
    local: bool = False
    leds: np.ndarray | None = None

    @property
    def digit(self):
        return int(self.votes.argmax()) if self.votes.max() > 0.24 else None

    @property
    def center(self):
        return projected_center(self.quad)

    @property
    def size(self):
        return np.linalg.norm(self.quad[0] - self.quad[2]) * 0.707

    def update(self, detection):
        delta = detection.quad - self.quad
        self.velocity += (0.52 if self.hits < 4 else 0.26) * delta.mean(0)
        # Suppress stationary corner jitter, retain fast translation.
        alpha = 0.85 if np.linalg.norm(delta.mean(0)) > max(1.4, self.size * 0.02) else 0.46
        self.quad += alpha * delta
        self.flow = False
        self.local = False
        self.last = detection
        self.hits += 1
        self.missing = 0
        self.votes *= 0.81
        if detection.digit is not None:
            self.votes[detection.digit] += detection.quality
        self.history.append(self.center)


class Tracker:
    def __init__(self, hold=6):
        self.hold = hold
        self.tracks = []
        self.next_id = 1
        self.focus = None
        self.previous = None

    def step(self, detections, frame=None):
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY) if frame is not None else None
        costs = np.full((len(self.tracks), len(detections)), 1e4)
        for i, t in enumerate(self.tracks):
            t.quad += t.velocity
            for j, d in enumerate(detections):
                if d.team != t.last.team:
                    continue
                scale = np.linalg.norm(d.quad[0] - d.quad[2]) * 0.707
                size_change = abs(np.log(max(1, scale) / max(1, t.size)))
                dist = np.linalg.norm(projected_center(d.quad) - t.center) / max(t.size, 18)
                if dist > 1.7 + 0.38 * t.missing or size_change > 0.77:
                    continue
                different = t.digit is not None and d.digit is not None and t.digit != d.digit
                # Do not inherit a contradictory sticker ID when plates cross.
                if (
                    different
                    and t.digit in PRINT_DIGITS
                    and d.digit in PRINT_DIGITS
                    and t.last.score_for(t.digit) > 0.70
                    and d.score_for(d.digit) > 0.70
                ):
                    continue
                costs[i, j] = dist + 0.65 * size_change + 1.25 * different
        matched, updated = set(), set()
        for i, j in zip(*linear_sum_assignment(costs)):
            if costs[i, j] < 1e3:
                self.tracks[i].update(detections[j])
                matched.add(j)
                updated.add(i)
        for i, t in enumerate(self.tracks):
            if i not in updated:
                t.local = False
                if (
                    frame is not None
                    and self.hold
                    and t.digit in PRINT_DIGITS
                    and t.last.score_for(t.digit) > 0.65
                    and t.hits >= 2
                    and t.missing <= 2
                ):
                    recovered_print = recheck(frame, t.quad, t.last.team, t.digit)
                    if recovered_print is not None:
                        q, match = recovered_print
                        duplicate = any(
                            v is not t
                            and v.last.team == t.last.team
                            and np.linalg.norm(v.center - q.mean(0)) < 0.5 * t.size
                            for v in self.tracks
                        )
                        if not duplicate:
                            t.update(Detection.local_print(t.last.team, q, t.digit, match))
                            t.local = True
                            continue
                before = t.quad - t.velocity
                recovered = None
                if gray is not None and t.missing < self.hold and (not t.missing or t.flow):
                    recovered = follow(self.previous, gray, frame, before, t.last.team)
                if recovered is not None and t.digit in PRINT_DIGITS:
                    # Shared borders can pass LK even if the numeral has changed.
                    plane = cv.extractChannel(frame, 2 if t.last.team == "red" else 0)
                    scores = dot_scores(plane, recovered)
                    if max(scores.values()) > 0.72 and scores[t.digit] < max(scores.values()) - 0.1:
                        recovered = None
                t.flow = recovered is not None
                if t.flow:
                    t.velocity = 0.45 * t.velocity + 0.55 * (recovered - before).mean(0)
                    t.quad = recovered
                    t.history.append(t.center)
                else:
                    t.velocity *= 0.85
                t.missing += 1
        self.previous = gray
        self.tracks = [t for t in self.tracks if t.missing <= self.hold]
        for j, d in enumerate(detections):
            if j not in matched:
                t = Track(self.next_id, d, d.quad.copy())
                t.update(d)
                self.tracks.append(t)
                self.next_id += 1
        for t in self.tracks:
            t.leds = None
            if (
                frame is not None
                and not t.missing
                and t.digit in PRINT_DIGITS
                and t.last.score_for(t.digit) > 0.63
            ):
                t.leds = chamfer_points(frame, t.quad)
        # Keep the detail panels on one track until it disappears.
        choices = sorted(
            self.tracks,
            key=lambda t: (not t.missing, t.id == self.focus, t.size * t.last.quality),
            reverse=True,
        )
        self.focus = choices[0].id if choices else None
        return choices
