"""V5.2 full camera view and synchronised detail of one observed panel."""
import cv2 as cv
import numpy as np
from .rotor_view import line, tag, overlay, STEEL, DIM
from .view import NAVY, WHITE, MINT, GOLD, text, dot

CORAL = (103, 110, 255)
GREEN = (138, 244, 82)
PANEL = (60, 47, 29)
CORNER = (GOLD, (255, 221, 0), (220, 83, 247), GREEN)


def frame_marks(dst, v, transform, detail=False):
    preview = v.preview
    for i, slot in sorted(enumerate(v.slots), key=lambda pair: pair[1]["observed"]):
        q = transform(np.array(slot["outline_px"]))
        if not np.isfinite(q).all() or np.max(np.abs(q)) > 1e5:
            continue
        observed = slot["observed"]
        if not observed:
            if detail:
                continue
            for a, b in zip(q, np.roll(q, -1, axis=0)):
                n = max(1, min(80, round(np.linalg.norm(b - a) / 10)))
                for k in range(n):
                    line(dst, a+(b-a)*k/n, a+(b-a)*(k+.6)/n, GOLD)
            continue
        color = GREEN if i == preview.index else MINT
        cv.polylines(dst, [np.int32(q)], True, NAVY, 4, cv.LINE_AA)
        cv.polylines(dst, [np.int32(q)], True, color, 2, cv.LINE_AA)
        for p, c in zip(q, CORNER):
            dot(dst, p, 5, NAVY)
            dot(dst, p, 4 if detail else 3, c)
        if not detail:
            tag(dst, [q[:, 0].mean(), q[:, 1].max()+17], f'{slot["slot"]} · {slot["digit"]}', color)
    if preview.path is None:
        return
    path = transform(preview.path)
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    if arc[-1] > 1:
        # Sample in screen pixels so the gaps stay legible in both views.
        d = np.arange(0, arc[-1], 11)
        for start, end in zip(d, d+6):
            a, b = np.array([np.interp([start, end], arc, col) for col in path.T]).T
            line(dst, a, b, NAVY, 4)
            line(dst, a, b, CORAL, 2)
    dot(dst, path[0], 5, NAVY)
    dot(dst, path[0], 3, WHITE)
    end = tuple(np.int32(path[-1]))
    for thickness, color in [(5, NAVY), (2, CORAL)]:
        cv.circle(dst, end, 10, color, thickness, cv.LINE_AA)
        for direction in ((1, 0), (0, 1), (-1, 0), (0, -1)):
            vec = np.array(direction)
            line(dst, end + 7*vec, end + 15*vec, color, thickness)


def close_up(dst, frame, v, scale):
    """Redraw in original image coordinates, including near the sensor edges."""
    p = v.preview
    if not v.slots or p.index is None:
        text(dst, 30, 100, "等待清晰的装甲板", 22, WHITE, True)
        text(dst, 30, 142, "按 P 检查单板位姿，按 6 返回预测视图", 16, DIM)
        return None
    slot = v.slots[p.index]
    points = np.array(slot["outline_px"])
    if p.path is not None:
        points = np.vstack([points, p.path])
    if not np.isfinite(points).all():
        return None
    wh = np.array(dst.shape[1::-1])
    sensor = np.array(frame.shape[1::-1])
    zoom = min(scale*1.8, np.min((wh-40)/np.maximum(1., np.ptp(points, axis=0))))
    center = (points.max(axis=0)+points.min(axis=0))/2
    origin = np.clip(center*zoom-wh/2, 0, np.maximum(0, sensor*zoom-wh))
    matrix = np.array([[zoom, 0., -origin[0]], [0., zoom, -origin[1]]])
    cv.warpAffine(frame, matrix, tuple(wh), dst=dst, borderValue=PANEL)
    frame_marks(dst, v, lambda a: a*zoom-origin, detail=True)
    return zoom/scale


class PredictionView:
    def __init__(self, vehicle):
        self.vehicle = vehicle
        self.settings = ""

    def render(self, frame, tracks, index, total, ms, source, traditional=False):
        v = self.vehicle
        p, s = v.preview, v.state
        im = np.full((810, 1440, 3), NAVY, np.uint8)
        active = p.status == "TRACK"
        color = GREEN if active else GOLD if p.status == "HOLD" else DIM
        text(im, 24, 30, "RM  2027    /    V5.2", 21, MINT, True)
        text(im, 265, 30, "装甲板运动预测", 22, WHITE, True)
        text(im, 938, 30, f"{source}    {self.settings}    #{index}    {ms:.1f} ms", 16, DIM, right=True)

        h, w = frame.shape[:2]
        scale = min(944/w, 708/h)
        camera = cv.resize(frame, (round(w*scale), round(h*scale)))
        if v.slots:
            frame_marks(camera, v, lambda a: a*scale)
        else:
            overlay(camera, scale, v, tracks)
        x = (944-camera.shape[1])//2
        y = 60 + (708-camera.shape[0])//2
        im[y:y+camera.shape[0], x:x+camera.shape[1]] = camera

        im[60:314, 964:1420] = PANEL
        ratio = close_up(im[60:314, 964:1420], frame, v, scale)
        cv.rectangle(im, (963,59), (1420,314), color, 1)
        label = "局部放大" if ratio is None else f"局部放大   {ratio:.1f}×"
        text(im, 964, 30, label, 18, WHITE, True)
        text(im, 1420, 30, p.status, 18, color, True, True)
        focus = v.slots[p.index] if p.index is not None and v.slots else None
        title = f'{focus["slot"]}   /   {focus["digit"]} 号板' if focus else "等待观测"
        text(im, 967, 353, title, 24, WHITE, True)
        text(im, 1418, 353, f"+{v.forecast_ms} ms", 24, CORAL, True, True)
        text(im, 967, 390, p.reason, 17, color)
        line(im, (965,415), (1419,415), STEEL)
        def coord(point):
            return "—" if point is None else f"{point[0]:.1f} ,  {point[1]:.1f}  px"
        def row(pos, label, value, ink=WHITE):
            text(im, 967, pos, label, 17, DIM)
            text(im, 1417, pos, value, 18, ink, True, True)
        row(446, "当前板心", coord(focus["center_px"] if focus and focus["observed"] else None))
        row(486, "预测板心", coord(p.path[-1] if active else None), CORAL)
        row(526, "画面位移", f"{np.linalg.norm(p.path[-1]-p.path[0]):.1f} px" if active else "—")
        line(im, (965,555), (1419,555), STEEL)
        row(585, "板心距离", f"{p.distance/1000:.2f} m" if p.distance else "—")
        row(625, "角速度", f"{s.omega:+.2f} rad/s" if s and s.ready else "—")
        row(665, "本帧观测", f"{len(s.observed) if s else 0} / 4")
        if v.moving:
            row(705, "重投影 RMS", "—" if v.rotor.rms is None else f"{v.rotor.rms:.2f} px")
        else:
            row(705, "拟合残差", "—" if v.fit_error is None else f"{v.fit_error:.1f} mm")
        text(im, 967, 748, "移动中心" if v.moving else "固定转轴", 16, MINT, True)
        text(im, 1417, 748, "原图坐标    /    视觉预测", 16, DIM, right=True)
        text(im, 22, 789, "实线   有观测", 15, GREEN, True)
        text(im, 182, 789, "虚线   模型推算", 15, GOLD, True)
        text(im, 352, 789, "白点   当前板心", 15, WHITE, True)
        text(im, 522, 789, "红圈   预测板心", 15, CORAL, True)
        text(im, 1417, 789, "5  整车     6  预测     P  位姿     R  重置     空格  暂停     Q  退出", 15, DIM, right=True)
        return im
