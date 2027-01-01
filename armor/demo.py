"""Procedural camera test with known plate centres, scale, yaw and a short occlusion."""
import cv2 as cv
import numpy as np
from .synthetic import panel, UNIT

FPS, COUNT = 30, 240


def background():
    h, w = 720, 1280
    y, x = np.mgrid[:h, :w]
    light = (
        44
        + 48 * y / h
        - 24 * ((x - 640) / 640) ** 2
        + np.random.default_rng(27).normal(0, 2, (h, w))
    )
    bg = (light[..., None] + [10, 3, -6]).clip(0, 255).astype("uint8")
    for x in range(0, 1281, 80):
        cv.line(bg, (x, 0), (x, h), (87, 77, 66), 1)
    for y in range(0, 721, 80):
        cv.line(bg, (0, y), (w, y), (87, 77, 66), 1)
    for y in (240, 480):
        cv.rectangle(bg, (0, y - 13), (w, y + 13), (41, 35, 27), -1)
        cv.line(bg, (0, y - 10), (w, y - 10), (143, 137, 119), 2)
        for x in range(20, 1280, 40):
            cv.circle(bg, (x, y), 3, (95, 87, 72), -1)
    cv.putText(bg, "RMU   /   MOTION TEST", (42, 60), 0, 0.8, (186, 179, 161), 2, cv.LINE_AA)
    cv.putText(bg, "02    TRACKS", (1050, 60), 0, 0.8, (186, 179, 161), 2, cv.LINE_AA)
    return bg


def hardware(digit):
    tile = np.zeros((144, 176, 3), np.uint8)
    cv.rectangle(tile, (6, 7), (170, 137), (14, 13, 12), -1)
    cv.rectangle(tile, (8, 9), (168, 135), (67, 60, 56), 3)
    cv.rectangle(tile, (18, 12), (158, 132), (38, 32, 29), -1)
    for x in (17, 159):
        for y in (18, 126):
            cv.circle(tile, (x, y), 4, (95, 96, 95), -1)
            cv.line(tile, (x - 2, y), (x + 2, y), (25, 26, 25), 1)
    power = panel(digit, width=0.32 if digit == 1 else 0.52, height=0.72, border=3, strength=235)
    power[::3] = power[::3] * 0.66
    tint = [0.10, 0.42, 1.36] if digit == 1 else [1.36, 0.62, 0.08]
    emit = power[:, :, None] * np.float32(tint)
    body = tile[24:121, 40:137]
    body[:] = np.clip(body * 0.55 + emit + 0.62 * cv.GaussianBlur(emit, (0, 0), 3), 0, 255)
    return tile


def trajectory(i):
    u = i / (COUNT - 1)
    theta = 2 * np.pi * u
    for j in [0, 1]:
        phi = theta + j * np.pi
        x = 640 - 445 * np.cos(phi)
        y = 240 + 240 * j + 34 * np.sin(2 * phi + 0.8 * j)
        yaw = 0.73 * np.sin(1.5 * phi)
        roll = 0.15 * np.cos(2 * phi)
        size = (95 if not j else 72) + 22 * np.sin(phi + 0.5)
        px, py = (UNIT - 0.5).T
        z = 1 + px * np.sin(yaw) * 0.23
        dx = px * size * np.cos(yaw) * 1.17 / z
        dy = py * size / z
        q = np.stack(
            (x + dx * np.cos(roll) - dy * np.sin(roll), y + dx * np.sin(roll) + dy * np.cos(roll)),
            axis=1,
        ).astype("f")
        yield j, q


def frames():
    bg = background()
    tiles = [hardware(d) for d in (1, 3)]
    for i in range(COUNT):
        frame = bg.copy()
        for j, q in trajectory(i):
            low = np.maximum(0, np.floor(q.min(0) - [155, 105]).astype(int))
            high = np.minimum([1280, 720], np.ceil(q.max(0) + [155, 105]).astype(int))
            view = frame[low[1] : high[1], low[0] : high[0]]
            m = cv.getPerspectiveTransform(UNIT * 64 + np.float32([56, 40]), q - low.astype("f"))
            cv.warpPerspective(
                tiles[j],
                m,
                (view.shape[1], view.shape[0]),
                dst=view,
                borderMode=cv.BORDER_TRANSPARENT,
            )
            if not j and 61 <= i <= 64:
                cv.rectangle(frame, (560, 110), (850, 355), (90, 82, 71), -1)
                cv.putText(frame, "OCCLUSION", (607, 243), 0, 1, (210, 206, 197), 2, cv.LINE_AA)
        yield cv.GaussianBlur(frame, (5, 5), 0.95)
