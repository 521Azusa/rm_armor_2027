"""V4 ten-point view. Only measured points and accepted poses are drawn."""
import numpy as np
import cv2 as cv
from .view import (
    NAVY,
    WHITE,
    INK,
    TEAL,
    SLATE,
    LINE,
    MINT,
    GOLD,
    text,
    dot,
    name,
    track_color,
    project_view,
)

VIOLET = (244, 145, 222)
CYAN = (249, 223, 38)
COLORS = [MINT] * 4 + [GOLD] * 4 + [VIOLET] * 2
CROSS = (189, 190, 191)
DARK = (35, 24, 12)


def paint(view, obs, ratio, offset, detail=False):
    if obs is None:
        return
    pose = obs.pose
    if pose:
        outline = np.rint(pose.projected * ratio + offset).astype("i")
        cv.polylines(view, [outline], True, DARK, 3, cv.LINE_AA)
        cv.polylines(view, [outline], True, WHITE, 1, cv.LINE_AA)
        axis = np.rint(pose.axis * ratio + offset).astype("i")
        for pt, color in zip(axis[1:], [(65, 86, 255), (101, 243, 134), CYAN]):
            if np.linalg.norm(pt - axis[0]) > 3:
                for c, width in [(DARK, 5), (color, 2)]:
                    cv.arrowedLine(
                        view, tuple(axis[0]), tuple(pt), c, width, cv.LINE_AA, tipLength=0.23
                    )
        dot(view, axis[0], 4, DARK)
        dot(view, axis[0], 2, CYAN)
    pts = obs.uv * ratio + offset
    for i, point in enumerate(pts):
        p = tuple(np.rint(point).astype("i"))
        if obs.used[i]:
            col = COLORS[i]
            r = 6 if detail else 3
            dot(view, p, r + 2, DARK)
            dot(view, p, r, col)
            if detail:
                dot(view, p, 2, DARK)
        else:
            col = CROSS
            for color, width in [(DARK, 5), (CROSS, 2)]:
                cv.drawMarker(
                    view, p, color, cv.MARKER_TILTED_CROSS, 16 if detail else 9, width, cv.LINE_AA
                )
        if detail:
            # Offset along the outward direction of each lamp row even at high roll.
            side = pts[9] - pts[8]
            vertical = (pts[1] + pts[2] - pts[0] - pts[3]) * 0.5
            direction = (
                -side
                if i == 8
                else side
                if i == 9
                else -vertical
                if i in (0, 3, 4, 7)
                else vertical
            )
            label = point + direction * (25 / max(1, np.linalg.norm(direction)))
            x, y = np.clip(np.rint(label), 13, [view.shape[1] - 14, view.shape[0] - 14]).astype(int)
            dot(view, (x, y), 11, DARK)
            text(view, x - 4, y, str(i), 14, col, True)


class PoseView:
    def __init__(self):
        self.camera = None
        self.remaining = None
        self.hik_settings = None
        a = np.full((810, 1440, 3), (248, 247, 245), np.uint8)
        a[:74] = NAVY
        a[72:75, :478] = MINT
        text(a, 32, 37, "RMU  2027", 25, MINT, True)
        text(a, 216, 37, "10 点定位与单板位姿", 25, WHITE, True)
        text(a, 519, 37, "V4", 19, MINT, True)
        text(a, 30, 108, "实时观测", 20, INK, True)
        text(a, 928, 108, "关键点放大", 20, INK, True)
        a[719:] = NAVY
        for i, (start, s) in enumerate(
            [(32, "横排端点"), (181, "横排内点"), (326, "竖边中点"), (473, "已剔除"), (602, "板面法向"), (752, "重投影")]
        ):
            if i == 3:
                cv.drawMarker(a, (start + 9, 765), CROSS, cv.MARKER_TILTED_CROSS, 16, 2, cv.LINE_AA)
            elif i == 4:
                cv.arrowedLine(
                    a, (start - 1, 765), (start + 18, 765), CYAN, 2, cv.LINE_AA, tipLength=0.34
                )
            elif i == 5:
                cv.rectangle(a, (start, 759), (start + 18, 771), WHITE, 1)
            else:
                dot(a, (start + 9, 765), 6, [MINT, GOLD, VIOLET][i])
            text(a, start + 29, 765, s, 17, WHITE)
        for x, s in [(929, "偏航"), (1096, "俯仰"), (1265, "滚转")]:
            text(a, x, 518, s, 16, SLATE)
        a[582:584, 928:1410] = LINE
        text(a, 928, 610, "光轴深度 Z", 16, SLATE)
        text(a, 1176, 610, "重投影 RMS", 16, SLATE)
        self.bg = a

    def render(self, frame, tracks, index, total, ms, source, traditional=False):
        a = self.bg.copy()
        camera = self.camera
        h, w = frame.shape[:2]
        t = tracks[0] if tracks else None
        obs = t.observation if t else None
        pose = obs.pose if obs else None
        if self.hik_settings:
            text(a, 596, 37, self.hik_settings, 17, WHITE, True)
        text(a, 832, 37, source, 17, MINT, True)
        text(a, 1014, 37, f"{ms:.1f} ms", 17, WHITE, True)
        msg = (
            f"FRAME   {index:05d}"
            if self.remaining is None
            else f"剩余   {self.remaining} s   /   Q 结束"
        )
        text(a, 1408, 37, msg, 18, WHITE, True, True)
        text(a, 154, 108, f"{w} × {h}", 16, SLATE)
        status = (
            "搜索中"
            if not t
            else "暂时丢失"
            if not obs
            else "朝向突变，等待确认"
            if obs.pending
            else "点位不足或误差大"
            if not pose
            else "光流续跟"
            if t.flow
            else "局部复检"
            if t.local
            else "位姿已解算"
        )
        if t:
            status = f"#{t.id:02d}    {name(t,t.digit)}     " + status
        text(a, 898, 108, status, 17, TEAL if pose else SLATE, True, True)
        text(a, 1410, 108, f"有效点   {int(obs.used.sum()) if obs else 0} / 10", 18, TEAL, True, True)
        view = a[140:690, 30:898]
        ratio = min(868 / w, 550 / h)
        shift = project_view(view, frame, np.float32([w / 2, h / 2]), ratio)
        for tr in reversed(tracks):
            if tr.observation is not None:
                paint(view, tr.observation, ratio, shift)
                if len(tracks) > 1:
                    points = tr.observation.uv * ratio + shift
                    x = int(np.clip(points[:, 0].mean() - 55, 0, view.shape[1] - 110))
                    y = int(points[:, 1].min()) - 44
                    if y < 0:
                        y = int(np.clip(points[:, 1].max() + 12, 0, view.shape[0] - 30))
                    view[y : y + 30, x : x + 110] = NAVY
                    dot(view, (x + 13, y + 15), 5, track_color(tr))
                    text(
                        view,
                        x + 26,
                        y + 15,
                        f"{'R' if tr.last.team=='red' else 'B'} {tr.digit if tr.digit is not None else '?'}   #{tr.id:02d}",
                        16,
                        WHITE,
                        True,
                    )
        crop = a[140:477, 928:1410]
        if obs:
            q = t.quad if t.flow else t.last.quad
            s = min(350 / max(1, np.ptp(q[:, 0])), 246 / max(1, np.ptp(q[:, 1])))
            off = project_view(crop, frame, (q.max(0) + q.min(0)) * 0.5, s)
            paint(crop, obs, s, off, True)
        else:
            crop[:] = NAVY
            text(crop, 156, 166, "等待有效观测", 21, WHITE, True)
        for i, x in enumerate((928, 1096, 1265)):
            text(a, x, 553, f"{pose.angles[i]:+.1f}°" if pose else "—", 26, INK, True)
        z = "—"
        if pose:
            z = f"{pose.t[2,0]:.0f} mm" if camera.metric else f"{pose.t[2,0]:.2f} 板宽"
        text(a, 928, 646, z, 23, INK, True)
        text(a, 1176, 646, f"{pose.rms:.2f} px" if pose else "—", 23, INK, True)
        note = "相机已标定" if camera.calibrated else "焦距估算"
        note += "  /  " + ("已设灯框尺寸" if camera.metric else "以灯框宽为单位")
        if pose and pose.ambiguous:
            note += "  /  朝向有歧义"
        text(a, 928, 687, note, 15, SLATE)
        text(a, 1409, 765, "P  位姿      C  四角      V  对比      S  保存原帧", 16, MINT, True, True)
        return a
