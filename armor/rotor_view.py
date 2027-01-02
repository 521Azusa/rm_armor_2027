"""Live camera and vehicle-centred top view for V5 and V5.1."""
import cv2 as cv
import numpy as np
from .view import text, dot, INK, NAVY, WHITE, LINE, GOLD, MINT, TEAL, SLATE
from .rotor import OFFSETS, RADIUS_MM

BLUE = (255, 175, 94)
STEEL = (100, 75, 48)
DIM = (200, 182, 159)


def line(im, a, b, color, width=1):
    cv.line(im, tuple(np.int32(a)), tuple(np.int32(b)), color, width, cv.LINE_AA)


def plus(im, p):
    if np.all(np.isfinite(p)) and np.max(np.abs(p)) < 1e5:
        cv.drawMarker(im, tuple(np.int32(p)), NAVY, cv.MARKER_CROSS, 17, 4, cv.LINE_AA)
        cv.drawMarker(im, tuple(np.int32(p)), GOLD, cv.MARKER_CROSS, 15, 2, cv.LINE_AA)


def tag(im, center, label, color):
    x = int(np.clip(center[0] - 27, 0, im.shape[1] - 55))
    y = int(np.clip(center[1], 13, im.shape[0] - 14))
    cv.rectangle(im, (x, y-12), (x+54, y+12), NAVY, -1)
    text(im, x+8, y, label, 15, color, True)


def overlay(im, scale, vehicle, tracks):
    if not vehicle.slots:
        for tr in tracks:
            if tr.missing or tr.digit not in (4, 7):
                continue
            q = tr.quad * scale
            cv.polylines(im, [np.int32(q)], True, MINT, 2, cv.LINE_AA)
            obs = tr.observation
            if obs is not None:
                for p in obs.uv[obs.used] * scale:
                    dot(im, p, 2, WHITE)
            tag(im, [q[:, 0].mean(), q[:, 1].min()-16], f'  {tr.digit}', MINT)
        return
    if vehicle.moving:
        ring = vehicle.rotor.ring
        center = vehicle.project(ring.center[None])[0] * scale
        if np.max(np.abs(center)) < 1e5:
            p = tuple(np.int32(center))
            cv.circle(im, p, 8, NAVY, 4, cv.LINE_AA)
            cv.circle(im, p, 8, WHITE, 2, cv.LINE_AA)
            dot(im, p, 2, WHITE)
            if vehicle.center_ahead is not None:
                ahead = vehicle.project(vehicle.center_ahead[None])[0] * scale
                if 5 < np.linalg.norm(ahead-center) < 1e4:
                    cv.arrowedLine(im, p, tuple(np.int32(ahead)), WHITE, 2, cv.LINE_AA, tipLength=.28)
    # Paint the estimates first so they never cover a coincident measured outline.
    for slot in sorted(vehicle.slots, key=lambda item: item["observed"]):
        q = np.array(slot["outline_px"]) * scale
        center = np.array(slot["center_px"]) * scale
        if not np.isfinite(q).all() or np.max(np.abs(q)) > 1e5:
            continue
        obs = slot["observed"]
        color = MINT if obs else BLUE
        if obs:
            cv.polylines(im, [np.int32(q)], True, NAVY, 4, cv.LINE_AA)
            cv.polylines(im, [np.int32(q)], True, color, 2, cv.LINE_AA)
        else:
            for a, b in zip(q, np.roll(q, -1, axis=0)):
                n = max(1, min(80, round(np.linalg.norm(b-a)/9)))
                for i in range(n):
                    line(im, a+(b-a)*i/n, a+(b-a)*(i+.58)/n, color, 2)
        if 0 <= center[0] < im.shape[1] and 0 <= center[1] < im.shape[0]:
            dot(im, center, 4, NAVY)
            dot(im, center, 3, color)
            y = q[:, 1].max()+17 if obs else q[:, 1].min()-17
            tag(im, [center[0], y], f'{slot["slot"]} · {slot["digit"]}', color)
    for slot in vehicle.slots:
        if slot["forecast_px"] is not None:
            plus(im, np.array(slot["forecast_px"]) * scale)


class RotorView:
    def __init__(self, vehicle):
        self.vehicle = vehicle
        self.settings = ""

    def render(self, frame, tracks, index, total, ms, source, traditional=False):
        v = self.vehicle
        s = v.state
        im = np.full((810, 1440, 3), (249, 247, 242), np.uint8)
        im[:66] = NAVY
        version = "V5.1" if v.moving else "V5"
        text(im, 24, 33, f"RM  2027    /    {version}", 22, MINT, True)
        text(im, 263, 33, "四板跟踪    /    移动轴心" if v.moving else "四板固定轴跟踪", 22, WHITE, True)
        text(im, 1414, 33, f"{source}    {self.settings}    #{index}    {ms:.1f} ms", 17, WHITE, right=True)
        h, w = frame.shape[:2]
        scale = min(832/w, 624/h)
        dst = cv.resize(frame, (round(w*scale), round(h*scale)), interpolation=cv.INTER_LINEAR)
        overlay(dst, scale, v, tracks)
        x, y = 440-dst.shape[1]//2, 398-dst.shape[0]//2
        im[y:y+dst.shape[0], x:x+dst.shape[1]] = dst
        im[86:504, 880:1416] = NAVY
        for col in range(908, 1416, 40):
            line(im, (col, 87), (col, 502), (58, 45, 25))
        for row in range(95, 504, 40):
            line(im, (880, row), (1415, row), (58, 45, 25))
        text(im, 900, 112, "俯视图", 18, WHITE, True)
        text(im, 1396, 112, f"R {RADIUS_MM:g} mm    /    {np.degrees(v.tilt):+g}°", 16, DIM, right=True)
        if s is None:
            title = "等待识别" if v.moving else ("转轴采样" if not v.rotor else "等待重锁")
            text(im, 924, 201, title, 25, MINT, True)
            text(im, 924, 251, v.hint, 17, WHITE)
            if v.moving:
                text(im, 924, 312, "让 4 或 7 号板清晰入镜，可直接边走边转", 17, DIM)
                text(im, 924, 350, "若始终未锁定，按 P 查看单板位姿", 17, DIM)
            elif not v.rotor:
                text(im, 924, 307, f"不同位置    {v.positions} / {v.MIN_POSITIONS}      横向跨度    {v.spread} / {v.MIN_SPREAD_MM} mm", 16, DIM)
                progress = min(1, v.positions/v.MIN_POSITIONS, v.spread/v.MIN_SPREAD_MM)
                line(im, (924, 345), (1370, 345), STEEL, 6)
                if progress:
                    line(im, (924, 345), (924+446*progress, 345), MINT, 6)
                text(im, 924, 392, f"本帧有效板心   {len(v.points)}     ·     覆盖充分后自动拟合", 16, WHITE)
        else:
            origin = np.array([1148, 295])
            top = lambda a: origin + np.array([np.sin(a), np.cos(a)]) * 128
            cv.circle(im, tuple(origin), 128, STEEL, 2, cv.LINE_AA)
            shift = np.zeros(2)
            if v.moving and v.center_ahead is not None:
                ring = v.rotor.ring
                shift = np.stack([ring.right, ring.front]) @ (v.center_ahead-ring.center)
                shift *= 128 / ring.radius
            for angle, slot in zip(s.phase + OFFSETS, v.slots):
                tp = top(angle)
                color = MINT if slot["observed"] else BLUE
                line(im, origin, tp, STEEL, 2)
                tangent = np.array([np.cos(angle), -np.sin(angle)]) * 20
                line(im, tp-tangent, tp+tangent, color, 9)
                tag(im, tp+(tp-origin)*.27, f'{slot["slot"]} · {slot["digit"]}', color)
                if v.center_ahead is not None:
                    future = top(angle + s.forecast(v.horizon_s) - s.phase) + shift
                    if 900 < future[0] < 1396 and 135 < future[1] < 462:
                        plus(im, future)
            dot(im, origin, 9, STEEL)
            dot(im, origin, 4, WHITE)
            if v.moving and 5 < np.linalg.norm(shift) < 150:
                cv.arrowedLine(im, tuple(origin), tuple(np.int32(origin+shift)),
                               WHITE, 2, cv.LINE_AA, tipLength=.3)
            text(im, 900, 480, f"观测 {len(s.observed)} / 4", 16, MINT, True)
            label = "相机朝向 ↑" if v.moving else "相机在下方"
            text(im, 1107, 480, label, 15, DIM)
            rpm = f"{s.omega*30/np.pi:+.1f} rpm" if s.ready else "等待预测"
            text(im, 1398, 480, rpm, 17, GOLD, True, True)
        for x, label in [(889, "板位"), (983, "来源"), (1100, "当前 / px"), (1275, f"+{v.forecast_ms} ms / px")]:
            text(im, x, 531, label, 16, SLATE, True)
        for i, slot in enumerate(v.slots):
            row = 572 + 40*i
            line(im, (880, row-20), (1416, row-20), LINE)
            text(im, 889, row, f'{slot["slot"]}   ·   {slot["digit"]}', 17, INK, True)
            obs = slot["observed"]
            text(im, 983, row, "OBS" if obs else "EST", 16, TEAL if obs else (176, 111, 39), True)
            for x, key in [(1100, "center_px"), (1275, "forecast_px")]:
                p = slot[key]
                text(im, x, row, f"{p[0]:.0f},  {p[1]:.0f}" if p is not None else "—", 17, INK)
        if not v.slots:
            text(im, 892, 620, "锁定后显示四块板的中心坐标", 18, SLATE)
        text(im, 24, 744, "OBS   当帧观测", 16, TEAL, True)
        text(im, 198, 744, "EST   模型推算", 16, (176, 111, 39), True)
        text(im, 375, 744, f"＋   {v.forecast_ms} ms 后的板心", 16, (24, 128, 184), True)
        if v.moving:
            text(im, 600, 744, "○ →   轴心与位移", 16, SLATE, True)
            status = v.hint
            if s is not None:
                speed = np.linalg.norm(v.rotor.velocity) / 1000
                status += f"    /    平移 {speed:.2f} m/s" if s.ready else "    /    等待测速"
                status += f"    /    深度 {v.rotor.ring.center[2]/1000:.2f} m"
        else:
            status = "慢转采样中" if not v.rotor else f"{v.hint}    /    拟合残差 {v.fit_error:.1f} mm"
        text(im, 1416, 744, status, 17, TEAL, True, True)
        line(im, (24, 763), (1416, 763), LINE)
        text(im, 24, 786, "R  重置跟踪      P  单板位姿      5  整车视图      6  预测视图      空格  暂停      S  保存原帧      Q  退出", 16, SLATE)
        text(im, 1416, 786, "编号仅在本段跟踪内有效", 16, SLATE, right=True)
        return im
