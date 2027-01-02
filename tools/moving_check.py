"""Reproducible moving-car check. Render the two print photos, then run the real CLI."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from armor.pose import Camera, BOARD4_SPAN_MM, OUTLINE
from armor.view import text, MINT, WHITE, NAVY
from main import HIK_CALIB

FPS, COUNT = 30, 240
CAM = Camera.create((1440, 1080), BOARD4_SPAN_MM, HIK_CALIB)
PITCH = np.deg2rad(12)
DOWN = np.array([0., np.cos(PITCH), np.sin(PITCH)])
FRONT = np.array([0., np.sin(PITCH), -np.cos(PITCH)])
RIGHT = np.array([1., 0., 0.])


def truth(t):
    # Define geometry independently of the estimator. Wheelbase motion in two directions.
    center = [0., 10., 2740.] + RIGHT * (390*np.sin(1.3*t-.85)) + FRONT * (185*np.sin(1.7*t))
    phase = .65 + 1.6*t + .36*np.sin(2*t)
    angles = (phase + np.arange(4)*np.pi/2)[:, None]
    radial = np.cos(angles)*FRONT + np.sin(angles)*RIGHT
    return center, radial, center + 262*radial


def project(points):
    return cv.projectPoints(points, np.zeros(3), np.zeros(3), CAM.K, CAM.D)[0][:, 0]


def generate(path):
    board4 = cv.imread(str(ROOT/'samples/board4.png'))[720:1490, 95:960]
    board7 = cv.imread(str(ROOT/'samples/board7.png'))
    photos = {
        4: (board4, np.float32([[217,832],[864,837],[849,1374],[220,1398]]) - np.float32([95,720])),
        7: (board7, np.float32([[79,95],[777,72],[783,680],[108,692]])),
    }
    background = np.full((1080,1440,3), (65,53,40), 'uint8')
    for x in range(20, 1440, 100):
        cv.line(background, (x, 0), (x, 1080), (75,62,47), 1)
    for y in range(40, 1080, 100):
        cv.line(background, (0, y), (1440, y), (75,62,47), 1)
    xy = CAM.xyz(OUTLINE)
    tilt = np.deg2rad(15)
    video = cv.VideoWriter(str(path), cv.VideoWriter_fourcc(*'MJPG'), FPS, (1440,1080))
    if not video.isOpened():
        raise RuntimeError('无法创建回放输入')
    try:
        for n in range(COUNT):
            t = n/FPS
            center, radial, points = truth(t)
            blank = 71 <= n < 73 or 152 <= n < 164
            image = background.copy()
            image[:95] = NAVY
            text(image, 32, 47, "仿真回放     /     贴纸照片合成", 30, MINT, True)
            text(image, 1400, 47, f"t = {t:.2f} s", 29, WHITE, right=True)
            if blank:
                text(image, 40, 1005, "整车遮挡", 31, WHITE)
            else:
                for digit, u, p in zip([4,7,4,7], radial, points):
                    normal = np.cos(tilt)*u - np.sin(tilt)*DOWN
                    if normal @ (-p/np.linalg.norm(p)) < .38:
                        continue
                    vertical = np.cos(tilt)*DOWN + np.sin(tilt)*u
                    q = project(p + xy[:,:2] @ np.stack([np.cross(u, DOWN), vertical]))
                    photo, src = photos[digit]
                    # Crop the warp to the projected panel and preserve the surrounding scene.
                    x, y = np.int32(q.mean(axis=0)) - 130
                    dst = image[y:y+260, x:x+260]
                    H = cv.getPerspectiveTransform(src, np.float32(q-[x,y]))
                    cv.warpPerspective(photo, H, (260,260), dst=dst, borderMode=cv.BORDER_TRANSPARENT)
            video.write(cv.GaussianBlur(image, (3,3), .62))
    finally:
        video.release()


def score(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len(rows) != COUNT:
        raise RuntimeError("回放不完整")
    centers, predicted, single, double = [], [], 0, 0
    shifts = {}
    for n, row in enumerate(rows):
        v = row['vehicle']
        if not v['slots']:
            continue
        obs = sum(s['observed'] for s in v['slots'])
        single += obs == 1
        double += obs == 2
        t = n / FPS
        center, _, xyz = truth(t)
        centers.append(np.linalg.norm(center - v['axis_center_mm']))
        # Resolve the 180 degree label convention once, never per-frame.
        if v['epoch'] not in shifts:
            uv = np.array([s['center_px'] for s in v['slots']])
            shifts[v['epoch']] = min((0, 2), key=lambda k: np.linalg.norm(uv - np.roll(project(xyz), k, axis=0)))
        if v['slots'][0]['forecast_px'] is not None:
            future = project(truth(t+v["forecast_ms"]/1000)[2])
            uv = np.array([s['forecast_px'] for s in v['slots']])
            predicted.extend(np.linalg.norm(uv - np.roll(future, shifts[v['epoch']], axis=0), axis=1))
    print(f"合成序列 {len(rows)} 帧，输出 {len(centers)} 帧，单板 {single} 帧，双板 {double} 帧，编号段 {len(shifts)}")
    for label, values in [('轴心误差 mm', centers), (f'{v["forecast_ms"]} ms 四板预测误差 px', predicted)]:
        if not values:
            raise RuntimeError('未获得有效结果')
        print(label, '样本数', len(values), 'P50 / P95', np.round(np.percentile(values, [50, 95]), 2))
    if rows[161]['vehicle']['slots'] or not rows[-1]['vehicle']['slots']:
        raise RuntimeError("长遮挡或重锁验证失败")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('-o', '--output', type=Path, help="保存可视化 MP4")
    p.add_argument('--view', choices=['rotor', 'prediction'], default='rotor')
    p.add_argument('--forecast-ms', type=int, default=100)
    p.add_argument('--jsonl', type=Path, help="保留原始日志")
    args = p.parse_args()
    cv.setNumThreads(3)
    with TemporaryDirectory() as tmp:
        src, log = Path(tmp)/'moving.avi', args.jsonl or Path(tmp)/'result.jsonl'
        generate(src)
        cmd = [sys.executable, ROOT/'main.py', src, '--team', 'red', '--calib', HIK_CALIB,
               '--view', args.view, '--forecast-ms', str(args.forecast_ms), '--motion', 'moving', '--jsonl', log]
        if args.output:
            cmd.extend(['-o', args.output])
        subprocess.run(cmd, check=True)
        score(log)


if __name__ == '__main__':
    main()
