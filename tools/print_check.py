import cv2 as cv, numpy as np
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from armor.detect import Detector

import collections

cv.setNumThreads(4)
im = cv.imread(str(ROOT / "samples/board4.png"))[746:1450, 137:938]
# Manual straight-line intersections estimated from the bright dot centres.
src = np.float32([[217, 832], [864, 837], [849, 1374], [220, 1398]]) - [137, 746]


def examples():
    for size in [32, 56, 114, 220, 380]:
        for tilt in [0, 0.3, 0.55, 0.72]:
            for roll in [-16, 8]:
                for power in [1, 0.65, 0.48]:
                    q = np.float32([[-0.56, -0.5], [0.56, -0.5], [0.56, 0.5], [-0.56, 0.5]])
                    q[:, 1] /= 1 + tilt * q[:, 0] * 0.36
                    q[:, 0] *= 1 - tilt
                    q = q @ cv.getRotationMatrix2D((0, 0), roll, 1)[:, :2] * size
                    q = (q + [308, 260]).astype("f")
                    frame = cv.warpPerspective(
                        im,
                        cv.getPerspectiveTransform(src.astype("f"), q),
                        (640, 520),
                        borderValue=(88, 85, 86),
                    )
                    frame = cv.GaussianBlur(frame, (5, 5), 0.95)
                    frame = cv.convertScaleAbs(frame, alpha=power)
                    frame = cv.imdecode(
                        cv.imencode(".jpg", frame, [cv.IMWRITE_JPEG_QUALITY, 80])[1], 1
                    )
                    yield (size, tilt, roll, power), q, frame


if __name__ == "__main__":
    detector = Detector()
    misses = collections.Counter()
    count = correct = extra = 0
    for case, q, image in examples():
        count += 1
        results = detector(image)
        near = [d for d in results if np.linalg.norm(d.quad.mean(0) - q.mean(0)) < 0.3 * case[0]]
        extra += len(results) - len(near)
        if len(near) == 1 and near[0].team == "red" and near[0].digit == 4:
            correct += 1
        else:
            misses[case[0]] += 1
    print(
        f"Single-print variants: {correct}/{count}, extra regions: {extra}, failures by height: {dict(misses)}"
    )
