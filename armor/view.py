"""A fixed-size comparison view. All coordinates outside this module are input pixels."""
from functools import lru_cache
from pathlib import Path
import os
import cv2 as cv
import numpy as np
from PIL import ImageFont, ImageDraw, Image

# BGR
NAVY = (45, 34, 15)
INK = (61, 48, 25)
SLATE = (131, 115, 91)
TEAL = (136, 122, 0)
MINT = (203, 226, 94)
GOLD = (57, 204, 255)
WHITE = (255, 255, 255)
LINE = (226, 223, 214)
RED = (74, 78, 220)
BLUE = (214, 106, 20)
SIZE = (1440, 810)
FONT_DIR = Path("/usr/share/fonts/opentype/noto")


@lru_cache(None)
def font(size, bold):
    path = os.getenv("ARMOR_FONT") or FONT_DIR / (
        "NotoSansCJK-Bold.ttc" if bold else "NotoSansCJK-Regular.ttc"
    )
    try:
        return ImageFont.truetype(str(path), size, index=2 if not os.getenv("ARMOR_FONT") else 0)
    except OSError as e:
        raise RuntimeError("请安装 fonts-noto-cjk 或用 ARMOR_FONT 指定中文字体文件") from e


@lru_cache(512)
def label(s, size, bold):
    f = font(size, bold)
    x, y, r, b = f.getbbox(s, anchor="lm")
    a = Image.new("L", (max(1, r - x), max(1, b - y)))
    ImageDraw.Draw(a).text((-x, -y), s, 255, font=f, anchor="lm")
    return np.asarray(a)[:, :, None].astype("f") / 255


def text(im, x, y, s, size=17, color=INK, bold=False, right=False):
    mask = label(s, size, bold)
    h, w = mask.shape[:2]
    x = int(x) - (w if right else 0)
    y = int(y) - h // 2
    if x < 0 or y < 0 or y + h > im.shape[0] or x + w > im.shape[1]:
        return
    dst = im[y : y + h, x : x + w]
    dst[:] = dst * (1 - mask) + np.float32(color) * mask


def dot(im, p, r, c):
    cv.circle(im, tuple(np.int32(p)), r, c, -1, cv.LINE_AA)


def draw_quad(im, q, detail=False, missing=False):
    pts = np.int32(np.rint(q))
    cv.polylines(im, [pts], True, NAVY, 3, cv.LINE_AA)
    cv.polylines(im, [pts], True, GOLD if missing else MINT, 1, cv.LINE_AA)
    if not missing:
        for i, p in enumerate(pts):
            dot(im, p, 6 if detail else 4, NAVY)
            dot(im, p, 4 if detail else 2, GOLD if i == 0 else WHITE)


def name(track, digit):
    return ("红方" if track.last.team == "red" else "蓝方") + (
        "  ?" if digit is None else f"  {digit} 号"
    )


def track_color(t):
    return RED if t.last.team == "red" else BLUE


def base():
    a = np.full((810, 1440, 3), (248, 247, 244), np.uint8)
    a[:85] = NAVY
    a[84:87, :438] = MINT
    for i in range(4):
        x, y = 36 + 29 * (i % 2), 29 + 28 * (i // 2)
        dx, dy = (10 if i % 2 == 0 else -10), (10 if i < 2 else -10)
        cv.polylines(a, [np.int32([(x + dx, y), (x, y), (x, y + dy)])], False, MINT, 3, cv.LINE_AA)
    dot(a, (50, 43), 4, GOLD)
    text(a, 85, 43, "RMU 2027", 28, MINT, True)
    a[27:60, 252:253] = (106, 90, 67)
    text(a, 281, 43, "装甲板识别与角点跟踪", 27, WHITE, True)
    text(a, 36, 122, "输入画面", 21, INK, True)
    a[716:718, 36:1404] = LINE
    for x, s in [(36, "跟踪状态"), (263, "目标编号"), (501, "中心坐标 / px"), (776, "检测与跟踪")]:
        text(a, x, 745, s, 15, SLATE)
    for x in [234, 470, 745, 990]:
        a[738:787, x : x + 1] = LINE
    for x, c, s in [(1032, GOLD, "左上角"), (1153, WHITE, "其余角点"), (1292, MINT, "运动轨迹")]:
        if c == MINT:
            cv.line(a, (x - 10, 763), (x + 10, 763), TEAL, 3, cv.LINE_AA)
        else:
            dot(a, (x, 763), 7, NAVY)
            dot(a, (x, 763), 5, c)
        text(a, x + 20, 763, s, 17, INK)
    return a


class Dashboard:
    def __init__(self):
        self.bg = base()

    def render(self, frame, tracks, index, total, ms, source, traditional=False):
        a = self.bg.copy()
        h, w = frame.shape[:2]
        text(
            a,
            1404,
            43,
            f"FRAME   {index:05d}" + (f"   /   {total:05d}" if total else ""),
            19,
            WHITE,
            True,
            True,
        )
        text(a, 1110, 43, source, 17, MINT, True, True)
        text(a, 154, 122, f"{w} × {h}", 17, SLATE)
        text(a, 996, 122, f"当前检出  {sum(not t.missing for t in tracks)}", 17, TEAL, True, True)
        view = a[154:694, 36:996]
        view[:] = NAVY
        scale = min(960 / w, 540 / h)
        nw, nh = round(w * scale), round(h * scale)
        off = np.int32([(960 - nw) // 2, (540 - nh) // 2])
        x, y = off
        view[y : y + nh, x : x + nw] = cv.resize(frame, (nw, nh), interpolation=cv.INTER_LINEAR)
        for t in reversed(tracks):
            if len(t.history) > 1:
                pts = np.rint(np.array(t.history) * scale + off).astype("i")
                cv.polylines(view, [pts], False, NAVY, 4, cv.LINE_AA)
                cv.polylines(view, [pts], False, MINT, 2, cv.LINE_AA)
            quad = t.quad * scale + off
            draw_quad(view, quad, missing=t.missing)
            x = max(0, min(822, int(quad[:, 0].min())))
            y = int(quad[:, 1].min()) - 41
            if y < 0:
                y = min(505, int(quad[:, 1].max()) + 10)
            view[y : y + 31, x : x + 138] = NAVY
            view[y : y + 31, x : x + 4] = GOLD if t.missing else track_color(t)
            text(view, x + 13, y + 15, f"#{t.id:02d}", 15, MINT, True)
            text(view, x + 59, y + 15, "预测中" if t.missing else name(t, t.digit), 15, WHITE, True)
        t = tracks[0] if tracks else None
        visible = t is not None and not t.missing
        for k, head in enumerate(["传统视觉  /  边缘拟合", "卷积网络  /  角点回归"]):
            yy = 154 + k * 300
            text(a, 1028, yy - 32, f"0{k+1}", 18, TEAL, True)
            text(a, 1069, yy - 32, head, 19, INK, True)
            part = a[yy : yy + 202, 1028:1404]
            part[:] = NAVY
            result = (t.last.net if k else t.last.edge) if visible else None
            if result is None:
                s = "网络分支已关闭" if k and traditional else "等待检测" if not t else "暂时遮挡"
                if k and visible and not traditional:
                    s = "点阵匹配补检"
                text(part, 123, 102, s, 18, (196, 184, 151))
                continue
            text(a, 1404, yy - 32, name(t, result.digit), 17, track_color(t), True, True)
            # Use the same crop on both branches, even if their predictions differ.
            center = t.last.quad.mean(0)
            zoom = 124 / max(5, np.ptp(t.last.quad, axis=0).max())
            shift = np.float32([188, 101]) - zoom * center
            M = np.float32([[zoom, 0, shift[0]], [0, zoom, shift[1]]])
            cv.warpAffine(
                frame, M, (376, 202), dst=part, flags=cv.INTER_CUBIC, borderMode=cv.BORDER_REPLICATE
            )
            draw_quad(part, result.quad * zoom + shift, True)
            metric = "网络最高分" if k else "模板相似度"
            text(a, 1028, yy + 225, f"{metric}   {result.score:.3f}", 16, SLATE)
            text(a, 1404, yy + 225, f"局部放大   {zoom:.1f}×", 16, SLATE, False, True)
        if t:
            status = "短时预测" if t.missing else "跟踪中" if t.hits > 1 else "已检出"
            text(a, 36, 778, f"{status}   #{t.id:02d}", 21, TEAL, True)
            text(a, 263, 778, name(t, t.digit), 21, track_color(t), True)
            text(a, 501, 778, "( %.1f ,  %.1f )" % tuple(t.center), 21, INK, True)
        else:
            for x, s in [(36, "搜索中"), (263, "—"), (501, "—")]:
                text(a, x, 778, s, 21, SLATE, True)
        text(a, 776, 778, f"{ms:.2f} ms", 21, INK, True)
        if total:
            a[-4:, : round(1440 * min(index / total, 1))] = TEAL
        return a


# Camera view uses isolated corner marks. The four circles remain visible on
# saturated LEDs, and their centres are not covered by a bounding rectangle.
def markers(view, pts, numbered=True, flow=False):
    center = pts.mean(0)
    side = np.linalg.norm(np.roll(pts, 1, axis=0) - pts, axis=1).min()
    radius = int(np.clip(side * 0.085, 3, 10))
    for i, p in enumerate(pts):
        color = GOLD if flow or i == 0 else MINT
        pos = tuple(np.rint(p).astype("i"))
        for width, c in [(4, NAVY), (2, color)]:
            cv.circle(view, pos, radius, c, width, cv.LINE_AA)
        dot(view, pos, 2 if radius > 5 else 1, WHITE)
        if numbered and side > 21:
            vec = p - center
            vec = vec / max(1, np.linalg.norm(vec))
            cx, cy = np.rint(p + (radius + 19) * vec).astype("i")
            if 13 < cx < view.shape[1] - 13 and 13 < cy < view.shape[0] - 13:
                dot(view, (cx, cy), 12, NAVY)
                text(view, cx - 5, cy, str(i + 1), 16, color, True)


def project_view(dst, frame, center, scale):
    h, w = dst.shape[:2]
    shift = np.float32([w * 0.5, h * 0.5]) - center * scale
    m = np.float32([[scale, 0, shift[0]], [0, scale, shift[1]]])
    cv.warpAffine(frame, m, (w, h), dst=dst, flags=cv.INTER_LINEAR, borderValue=NAVY)
    return shift


class CornerView:
    def __init__(self, points="auto"):
        self.points = points
        self.bg = np.full((810, 1440, 3), NAVY, "uint8")
        text(self.bg, 30, 30, "RMU 2027", 22, MINT, True)
        text(self.bg, 184, 30, "四角点跟踪", 21, WHITE, True)
        self.bg[58:60, :] = MINT
        for k, s in enumerate(("左上", "右上", "右下", "左下")):
            x = 28 + 265 * k
            text(self.bg, x, 778, f"{k+1}  {s}", 17, GOLD if not k else MINT, True)
        text(self.bg, 1122, 778, "中心", 17, WHITE, True)

    def render(self, frame, tracks, index, total, ms, source, traditional=False):
        a = self.bg.copy()
        h, w = frame.shape[:2]
        t = tracks[0] if tracks else None
        have = t is not None and (not t.missing or t.flow)

        def positions(track):
            if self.points == "auto" and track.leds is not None:
                return track.leds
            return track.quad

        status = (
            "搜索中"
            if not t
            else "光流续跟"
            if t.flow
            else "暂时丢失"
            if t.missing
            else "局部复检"
            if t.local
            else "切角灯点"
            if positions(t) is t.leds
            else "边线交点"
        )
        text(a, 356, 30, status, 18, MINT if have and not t.flow else GOLD, True)
        if t:
            text(a, 495, 30, f"#{t.id:02d}   {name(t,t.digit)}", 18, WHITE, True)
        text(a, 833, 30, source, 17, WHITE, True)
        text(a, 978, 30, f"{w} × {h}", 16, WHITE)
        text(a, 1160, 30, f"{ms:.1f} ms", 16, MINT, True)
        text(a, 1410, 30, f"FRAME   {index:05d}", 16, WHITE, True, True)
        portrait = w / h < 1.22
        view = a[60:746, :592] if portrait else a[60:746]
        vh, vw = view.shape[:2]
        scale = min(vw / w, vh / h)
        offset = project_view(view, frame, np.float32([w / 2, h / 2]), scale)
        for track in reversed(tracks):
            if track.missing and not track.flow:
                continue
            q = positions(track) * scale + offset
            markers(view, q, not portrait, track.flow)
            x = int(np.clip(q[:, 0].mean() - 59, 0, vw - 118))
            y = int(q[:, 1].min()) - 60
            if y < 0:
                y = int(np.clip(q[:, 1].max() + 28, 0, vh - 32))
            view[y : y + 31, x : x + 118] = NAVY
            dot(view, (x + 15, y + 15), 5, track_color(track))
            text(
                view,
                x + 28,
                y + 15,
                f'{"R" if track.last.team=="red" else "B"} {track.digit if track.digit is not None else "?"}   ·   {track.id:02d}',
                16,
                WHITE,
                True,
            )
        if portrait:
            part = a[60:746, 596:]
            part[:] = (63, 49, 27)
            if have:
                scale = min(694 / max(1, np.ptp(t.quad[:, 0])), 542 / max(1, np.ptp(t.quad[:, 1])))
                shift = project_view(part, frame, t.quad.mean(0), scale)
                markers(part, positions(t) * scale + shift, True, t.flow)
            else:
                text(part, 320, 344, "等待装甲板进入画面", 20, WHITE)
        for i, p in enumerate([*positions(t), t.center] if have else [None] * 5):
            x = 110 + i * 265 if i < 4 else 1192
            text(a, x, 778, "—" if p is None else f"{p[0]:.1f},  {p[1]:.1f}", 18, WHITE, True)
        if total:
            a[806:, : round(1440 * min(index / total, 1))] = MINT
        return a
