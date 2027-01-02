"""Offline V4 check with known planar motion, simulated occlusion and no camera."""
import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter
import sys
import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from armor.pose import BOARD4_SPAN_MM, Camera, PoseEngine, OUTLINE
from armor.detect import Detector
from armor.tracker import Tracker
from armor.pose_view import PoseView
from main import Video

COUNT = 180


def frames(camera, digit=4):
    # Manual lamp centreline intersections on the supplied sticker photo.
    if digit == 7:
        ref = cv.imread(str(ROOT / "samples/board7.png"))
        src = np.float32([[79, 95], [777, 72], [783, 680], [108, 692]])
        cut = 705
    else:
        ref = cv.imread(str(ROOT / "samples/board4.png"))[720:1490, 95:960]
        src = np.float32([[217, 832], [864, 837], [849, 1374], [220, 1398]]) - np.float32([95, 720])
        cut = 695
    for i in range(COUNT):
        a = 2 * np.pi * i / COUNT
        pitch, yaw, roll = np.radians([9 * np.cos(a), 47 * np.sin(a), 56 * np.sin(2 * a)])
        R = (
            cv.Rodrigues(np.float64([0, 0, roll]))[0]
            @ cv.Rodrigues(np.float64([pitch, 0, 0]))[0]
            @ cv.Rodrigues(np.float64([0, yaw, 0]))[0]
        )
        t = np.float64([91 * np.sin(a), 34 * np.cos(2 * a), 505 - 110 * np.cos(a)])
        dst = cv.projectPoints(camera.xyz(OUTLINE), cv.Rodrigues(R)[0], t, camera.K, camera.D)[0][
            :, 0
        ].astype("f")
        img = ref
        mode = "full"
        if 63 <= i < 81:
            img = ref.copy()
            img[:, cut:] = 65
            mode = "right"
        img = cv.warpPerspective(
            img, cv.getPerspectiveTransform(src, dst), (640, 480), borderValue=(57, 48, 40)
        )
        img = cv.GaussianBlur(img, (3, 3), 0.6)
        if 120 <= i < 126:
            img[:] = 60
            mode = "blank"
        yield img, mode, R, t


def run(output=None, digit=4):
    cv.setNumThreads(4)
    cam = Camera.create((640, 480), BOARD4_SPAN_MM)
    tr = Tracker()
    engine = PoseEngine(cam)
    d = Detector(team="red")
    video = Video(output, 24) if output else None
    view = PoseView()
    view.camera = cam
    counts = Counter()
    errors = []
    try:
        for i, (frame, mode, R, t) in enumerate(frames(cam, digit)):
            start = perf_counter()
            ts = tr.step([a for a in d(frame) if a.digit == digit], frame)
            engine.step(frame, ts)
            ms = 1000 * (perf_counter() - start)
            o = ts[0].observation if ts else None
            p = o.pose if o else None
            counts[mode] += 1
            if p:
                counts[mode + "_pose"] += 1
                normal = cv.Rodrigues(p.r)[0][:, 2]
                angle = np.degrees(np.arccos(np.clip(normal @ R[:, 2], -1, 1)))
                errors.append([angle, abs(t[2] - p.t[2, 0]), p.rms])
                if mode == "right" and not o.used[[2, 3, 9]].any():
                    counts["right_rejected"] += 1
                if mode == "full" and o.used.all():
                    counts["full_ten"] += 1
            if video:
                title = {"right": "模拟右侧遮挡", "full": "模拟板面运动", "blank": "模拟完全遮挡"}[mode]
                video.write(view.render(frame, ts, i + 1, COUNT, ms, title))
    finally:
        if video:
            video.close()
    print(dict(counts))
    if errors:
        print("Normal (deg), abs Z (mm), reprojection RMS (px) / median, p95, max")
        print(np.percentile(errors, [50, 95, 100], axis=0).round(3))
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", type=Path, help="Optional MP4 preview")
    parser.add_argument("--digit", type=int, choices=(4, 7), default=4)
    args = parser.parse_args()
    if args.o and args.o.suffix.lower() != ".mp4":
        parser.error("Please specify an MP4 output")
    run(args.o, args.digit)
