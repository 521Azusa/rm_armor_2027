"""Offline V5 simulation. Synthetic keypoints -> V4 PnP -> ring fit -> phase tracker."""
import argparse
from pathlib import Path
import sys
import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from armor.pose import Camera, BOARD4_SPAN_MM, GRID, OUTLINE, solve
from armor.rotor import Ring, Rotor, OFFSETS, DIGITS, HORIZON_S, DEFAULT_TILT_DEG, center_sample
from armor.view import text, dot, INK, NAVY, TEAL, WHITE, SLATE, GOLD, MINT, LINE
from main import Video

FPS = 30
BLUE = (252, 174, 100)
STEEL = (96, 73, 45)
NAMES = "ABCD"


def project(cam, xyz):
    return cv.projectPoints(np.float64(xyz), np.zeros(3), np.zeros(3), cam.K, cam.D)[0][:, 0]


def simulate(cam, ring, phase, tilt, rng, tracking=False):
    # The tracker gets only the digit and translation, never ground-truth slot IDs.
    for digit, a in zip(DIGITS, phase + OFFSETS):
        radial = ring.radial(a)
        normal = radial * np.cos(tilt) - ring.down * np.sin(tilt)
        pos = ring.center + ring.radius * radial
        if normal @ (-pos / np.linalg.norm(pos)) < 0.38:
            continue
        uv = project(cam, ring.board(a, cam.xyz(GRID), tilt))
        uv += rng.normal(0, 0.22, uv.shape)
        mask = rng.random(len(uv)) > 0.08
        obs = solve(cam, uv, mask)
        point = center_sample(cam, obs, allow_ambiguous=tracking)
        if point is not None:
            yield digit, point


def line(img, a, b, c, width=1):
    cv.line(img, tuple(np.int32(a)), tuple(np.int32(b)), c, width, cv.LINE_AA)


def outline(img, pts, color, solid):
    for a, b in zip(pts, np.roll(pts, -1, axis=0)):
        if solid:
            line(img, a, b, color, 2)
        else:
            n = max(1, round(np.linalg.norm(b - a) / 9))
            for i in range(n):
                line(img, a + (b - a) * i / n, a + (b - a) * (i + 0.6) / n, color, 2)


def cross(img, p):
    for v in (np.array([8, 0]), np.array([0, 8])):
        line(img, p - v, p + v, NAVY, 4)
        line(img, p - v, p + v, GOLD, 2)


def draw(cam, ring, state, tilt, t):
    im = np.full((810, 1440, 3), (247, 246, 241), 'uint8')
    im[:76] = NAVY
    text(im, 32, 38, 'RM  2027    /    V5', 23, MINT, True)
    text(im, 264, 38, '四板固定轴跟踪', 25, WHITE, True)
    text(im, 1405, 38, f'合成验证     ·     {t:05.2f} s', 20, GOLD, True, True)
    text(im, 32, 110, '相机投影', 21, INK, True)
    text(im, 922, 110, '海康内参   /   原图 1440 × 1080   ·   局部视图', 16, SLATE, right=True)
    text(im, 954, 110, '俯视图', 21, INK, True)
    text(im, 1406, 110, f'半径 {ring.radius:g} mm', 17, SLATE, right=True)
    im[140:565, 32:926] = NAVY
    im[140:565, 954:1408] = NAVY
    for start, stop in [(32, 926), (954, 1408)]:
        for x in range(start + 22, stop, 40):
            line(im, (x, 140), (x, 564), (58, 45, 25))
        for y in range(152, 565, 40):
            line(im, (start, y), (stop - 1, y), (58, 45, 25))
    text(im, 54, 171, f'已接收   {len(state.observed)} / 4', 18, MINT, True)
    text(im, 903, 171, f'估计转速   {state.omega * 30 / np.pi:+.1f} rpm', 18, WHITE, right=True)
    text(im, 1181-42, 541, '相机在下方', 16, WHITE)
    screen = lambda uv: (uv - [720, 540]) * (894 / 1440) + [479, 352]
    top = lambda a: np.stack([np.sin(a), np.cos(a)], axis=-1) * 136 + [1181, 341]
    track = ring.center + ring.radius * ring.radial(np.linspace(0, np.pi*2, 240))
    cv.polylines(im, [np.int32(screen(project(cam, track)))], True, STEEL, 2, cv.LINE_AA)
    cv.circle(im, (1181, 341), 136, STEEL, 2, cv.LINE_AA)
    for c in [screen(project(cam, ring.center[None]))[0], (1181, 341)]:
        dot(im, c, 8, STEEL)
        dot(im, c, 3, WHITE)
    uv = project(cam, ring.centers(state.phase))
    future = state.forecast()
    predicted = None if future is None else project(cam, ring.centers(future))
    for i, a in enumerate(state.phase + OFFSETS):
        obs = i in state.observed
        color = MINT if obs else BLUE
        p = screen(uv[i])
        q = screen(project(cam, ring.board(a, cam.xyz(OUTLINE), tilt)))
        outline(im, q, color, obs)
        dot(im, p, 4, color)
        d = 1 if np.cos(a) >= 0 else -1
        tag = f'{NAMES[i]}  ·  {DIGITS[i]}'
        text(im, p[0] - 22, p[1] + d * 53, tag, 17, color, True)
        tp = top(a)
        line(im, (1181, 341), tp, STEEL, 2)
        tangent = np.array([np.cos(a), -np.sin(a)]) * 21
        line(im, tp - tangent, tp + tangent, color, 9)
        caption = tp + (tp - [1181, 341]) * 0.32
        text(im, caption[0] - 21, caption[1], tag, 16, color, True)
        if predicted is not None:
            cross(im, screen(predicted[i]))
            cross(im, top(future + OFFSETS[i]))
        x = 32 + 348 * i
        if i:
            line(im, (x - 15, 642), (x - 15, 752), LINE)
        text(im, x, 655, f'板位 {NAMES[i]}    /    数字 {DIGITS[i]}', 19, INK, True)
        text(im, x + 300, 655, 'OBS' if obs else 'EST', 16, TEAL if obs else (173, 102, 36), True, True)
        for y, label, val in [(697, '当前', uv), (730, '+100 ms', predicted)]:
            text(im, x, y, label, 16, SLATE)
            coord = '—' if val is None else f'{val[i, 0]:.1f} ,  {val[i, 1]:.1f}  px'
            text(im, x + 300, y, coord, 18, INK, y == 697, True)
    for x, c, label in [(32, TEAL, 'OBS   有模拟观测'), (263, (173, 102, 36), 'EST   几何推算'),
                        (470, (24, 128, 184), '＋   100 ms 后的板心')]:
        text(im, x, 599, label, 17, c, True)
    text(im, 1406, 599, '坐标基于原图，均为模型投影', 16, SLATE, right=True)
    line(im, (32, 623), (1406, 623), LINE)
    text(im, 32, 780, f'演示条件    /    轴心距 3 m    ·    相机俯角 12°    ·    板面法线仰角 {np.degrees(tilt):g}°    ·    关键点加噪与随机缺失', 16, SLATE)
    text(im, 1406, 780, 'A–D 仅在本段跟踪内有效', 16, SLATE, right=True)
    return im


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tilt-deg', type=float, default=DEFAULT_TILT_DEG,
                        help='仿真板面倾角，朝上为正，默认 %(default)g 度')
    parser.add_argument('--video', type=Path)
    parser.add_argument('--png', type=Path)
    args = parser.parse_args()
    if not -30 <= args.tilt_deg <= 30:
        parser.error('演示支持 -30 到 30 度')
    tilt = np.deg2rad(args.tilt_deg)
    cam = Camera.create((1440, 1080), BOARD4_SPAN_MM, ROOT/'config/mv-cs016-10uc.json')
    pitch = np.deg2rad(12)
    truth = Ring([0, 0, 3000], [0, np.cos(pitch), np.sin(pitch)])
    rng = np.random.default_rng(2027)
    sweep = [p for a in np.linspace(0, 2*np.pi, 180, endpoint=False)
             for _, p in simulate(cam, truth, a, tilt, rng)]
    ring = Ring.fit(sweep)
    print(f'模拟标定 {len(sweep)} 个板心，轴心误差 {np.linalg.norm(ring.center-truth.center):.2f} mm')
    tracker = Rotor(ring)
    video = Video(args.video, FPS) if args.video else None
    errors = []
    try:
        for frame in range(6 * FPS):
            t = frame / FPS
            # 20 rpm, two revolutions. All measurements disappear briefly on lap two.
            omega = 2*np.pi / 3
            angle = 0.24 + omega * t
            data = [] if 122 <= frame < 125 else list(simulate(cam, truth, angle, tilt, rng, tracking=True))
            state = tracker.step(t, data)
            if state is None:
                raise RuntimeError(f'第 {frame} 帧未锁定，请检查演示倾角')
            if state.forecast() is not None:
                pred = project(cam, ring.centers(state.forecast()))
                target = project(cam, truth.centers(angle + omega * HORIZON_S))
                errors.extend(np.linalg.norm(pred - target, axis=1))
            if video or (frame == 8 and args.png):
                img = draw(cam, ring, state, tilt, t)
                if frame == 8 and args.png and not cv.imwrite(str(args.png), img):
                    raise OSError(args.png)
                if video:
                    video.write(img)
    finally:
        if video:
            video.close()
    print(f'合成 +100 ms，{len(errors)} 个板心，模拟真值误差 P50 / P95 (px)', np.round(np.percentile(errors, [50, 95]), 2))


if __name__ == '__main__':
    main()
