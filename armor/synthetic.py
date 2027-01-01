"""Synthetic illuminated border and numeral samples. No reference pixels in training."""
import cv2 as cv
import numpy as np

GLYPHS = [
    "01110 11011 11011 11011 11011 11011 01110",
    "00110 01110 11110 00110 00110 00110 00110",
    "11110 00011 00011 00110 01100 11000 11111",
    "11110 00011 00011 01110 00011 00011 11110",
    "00011 00111 01111 11011 11111 00011 00011",
    "11111 11000 11000 11110 00011 00011 11110",
    "01111 11000 11000 11110 11011 11011 01110",
    "11111 00011 00110 00110 01100 01100 01100",
    "01110 11011 11011 01110 11011 11011 01110",
    "01110 11011 11011 01111 00011 00011 11110",
]
UNIT = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])


def glyph(digit, style=0, thickness=4):
    if style == 0:
        return np.uint8([[int(i) * 255 for i in row] for row in GLYPHS[digit].split()])
    if style == 1 and digit == 1:
        return np.uint8([[0, 1, 1], [1, 1, 1]] + [[0, 1, 1]] * 5) * 255
    a = np.zeros((56, 56), np.uint8)
    cv.putText(a, str(digit), (4, 44), [0, 0, 2, 3, 4][style], 1.55, 255, thickness, cv.LINE_AA)
    x, y, w, h = cv.boundingRect(a)
    return a[y : y + h, x : x + w]


def panel(digit, style=0, width=0.46, height=0.76, thickness=4, border=4, strength=205):
    a = np.zeros((97, 97), np.uint8)
    cv.rectangle(a, (16, 16), (80, 80), int(strength), border)
    if digit >= 0:
        w, h = round(64 * width), round(64 * height)
        x, y = 48 - w // 2, 48 - h // 2
        a[y : y + h, x : x + w] = cv.resize(
            glyph(digit, style, thickness),
            (w, h),
            interpolation=cv.INTER_NEAREST if style == 0 else cv.INTER_LINEAR,
        )
    return a


def training_pair(rng):
    u = rng.uniform
    d = int(rng.integers(11))
    width = u(0.24, 0.45) if d == 1 else u(0.38, 0.64)
    a = panel(
        d if d < 10 else -1,
        int(rng.integers(5)),
        width,
        u(0.59, 0.83),
        int(rng.integers(3, 8)),
        int(rng.integers(2, 7)),
        u(135, 255),
    )
    if d == 10:
        if u() < 0.25:
            a[:] = rng.integers(60, 256)
        for _ in range(int(rng.integers(5))):
            cv.line(
                a,
                tuple(rng.integers(22, 74, 2)),
                tuple(rng.integers(22, 74, 2)),
                255,
                int(u(2, 13)),
            )
    if u() < 0.55:
        a[::3] = a[::3] * u(0.25, 0.9)
    q = (UNIT * 32 + 8 + rng.normal(0, 1.3, (4, 2)) + rng.uniform(-1.2, 1.2, 2)).astype("f")
    warp = cv.getPerspectiveTransform(UNIT * 64 + 16, q)
    im = cv.warpPerspective(a, warp, (48, 48)).astype("f")
    if u() < 0.3:
        cv.line(im, (0, int(u(0, 48))), (47, int(u(0, 48))), u(20, 105), int(u(1, 4)))
    im = cv.GaussianBlur(im, (0, 0), u(0.35, 2.0))
    im = im * u(0.8, 1.45) + u(0, 35) + rng.normal(0, u(0, 12), im.shape)
    im = np.clip(im, 0, 255)
    return im.astype("f") / max(1, im.max()), d, (q - UNIT * 32 - 8).reshape(-1)
