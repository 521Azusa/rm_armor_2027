"""RMU 2027 armour recognition, tracking, comparison and JSON Lines export."""
import argparse
from fractions import Fraction
import json
from pathlib import Path
from time import perf_counter, time_ns
import os
import sys
import cv2 as cv
import numpy as np
from armor import demo
from armor.pose import BOARD4_SPAN_MM, Camera, PoseEngine
from armor.pose_view import PoseView
from armor.rotor import DEFAULT_TILT_DEG, RADIUS_MM, HORIZON_S
from armor.detect import Detector, MODEL
from armor.tracker import Tracker
from armor.geometry import PRINT_DIGITS
from armor.view import Dashboard, SIZE, CornerView

ROOT = Path(__file__).resolve().parent
SAMPLE = ROOT / "samples/board4.png"
SAMPLE7 = ROOT / "samples/board7.png"
HIK_CALIB = ROOT / "config/mv-cs016-10uc.json"


def parse_digits(value):
    fields = value.split(",")
    if any(len(x) != 1 or x not in "0123456789" for x in fields):
        raise argparse.ArgumentTypeError("请输入单个数字或用逗号分隔的数字，如 4,7")
    return frozenset(map(int, fields))


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", nargs="?", default=str(SAMPLE), help="图片、视频、相机编号、海康 USB 相机 hik 或 demo")
    p.add_argument("-o", "--output", type=Path, help="静态图 .png/.jpg 或视频 .mp4")
    p.add_argument("--jsonl", type=Path, help="逐帧记录，坐标基于裁剪后的输入")
    p.add_argument("--show", action="store_true", help="空格暂停、N 单步、C 切换角点、V 切换视图、S 保存原帧、Q 退出")
    p.add_argument(
        "--view", choices=["pose", "corners", "compare", "rotor", "prediction"], default="pose",
        help="P 位姿、C 角点、V 对比，5 整车视图 rotor，6 预测视图 prediction"
    )
    p.add_argument(
        "--points", choices=["auto", "lines"], default="auto", help="优先显示可分辨的切角灯点，或始终显示四条边线的交点"
    )
    p.add_argument(
        "--digit", "--digits", type=parse_digits, metavar="N[,N]", help="过滤识别结果，例如 4,7 或 7"
    )
    p.add_argument(
        "--motion", choices=["moving", "fixed"], default="moving",
        help="整车视图默认 V5.1 移动轴心，fixed 使用 V5 固定轴",
    )
    p.add_argument(
        "--forecast-ms", type=int, default=round(1000 * HORIZON_S),
        help="整车及预测视图的外推时间，20 到 300 ms，默认 %(default)d ms",
    )
    p.add_argument(
        "--tilt-deg", type=float, default=DEFAULT_TILT_DEG,
        help="V5 板面倾角，朝上为正，默认 %(default)g 度",
    )
    p.add_argument("--bili-layout", action="store_true", help="裁剪参考视频的左侧画面，仅用于相同排版的 16:9 视频")
    p.add_argument(
        "--camera-size",
        choices=["640x480", "1280x720"],
        default="1280x720",
        help="请求的相机分辨率，实际尺寸以窗口显示为准",
    )
    p.add_argument("--exposure", type=float, help="海康手动曝光，单位 μs，默认 10000")
    p.add_argument("--gain", type=float, help="海康手动增益，单位 dB，默认 8")
    p.add_argument("--calib", type=Path, help="JSON 标定文件，需含 K、dist、size")
    p.add_argument(
        "--span-mm", type=float, nargs=2, metavar=("WIDTH", "HEIGHT"), help="左右灯列和上下灯排中心距，单位毫米"
    )
    p.add_argument("--seconds", type=int, help="实时窗口运行秒数")
    p.add_argument("--team", choices=["red", "blue", "both"], default="both")
    p.add_argument("--threshold", type=int, default=58, help="颜色差值下限，默认 58")
    p.add_argument("--min-side", type=int, default=11, help="候选轮廓包围框最短边，单位像素")
    p.add_argument("--hold", type=int, default=6, help="预测保留的最大帧数")
    p.add_argument("--limit", type=int, help="最多处理的帧数")
    p.add_argument("--edge-only", action="store_true", help="只运行传统视觉")
    p.add_argument("--model", type=Path, default=MODEL, help="自训练同结构 ONNX 权重")
    args = p.parse_args()
    if args.seconds is not None and args.seconds < 1:
        p.error("运行时间须大于零")
    if args.source == "hik" and args.calib is None:
        args.calib = HIK_CALIB
    if not 20 <= args.forecast_ms <= 300:
        p.error("--forecast-ms 应为 20 到 300 之间的整数")
    if args.view in ("rotor", "prediction"):
        if not args.calib:
            p.error("V5 需要 --calib 指定标定文件，hik 自动读取海康标定")
        if not -45 <= args.tilt_deg <= 45:
            p.error("V5 板面倾角应在 -45 到 45 度之间")
        if args.digit is not None and args.digit != {4, 7}:
            p.error("V5 需要同时识别 4、7 两种板")
        args.digit = frozenset((4, 7))
    if args.calib and args.bili_layout:
        p.error("标定配置不适用于参考视频裁剪")
    if args.source != "hik" and (args.exposure is not None or args.gain is not None):
        p.error("--exposure 和 --gain 仅适用于 hik 输入")
    if args.source == "hik" and not (args.show or args.output or args.jsonl):
        args.show = True
    use_sticker = (
        bool(args.digit and args.digit.intersection(PRINT_DIGITS))
        or args.source.isdecimal()
        or args.source == "hik"
        or Path(args.source).resolve()
        in (SAMPLE, SAMPLE7, ROOT / "samples/board4.jpg", ROOT / "samples/board4-motion.mp4")
    )
    args.default_span = BOARD4_SPAN_MM if use_sticker else None
    if (
        not 1 <= args.threshold <= 255
        or args.min_side < 4
        or args.hold < 0
        or (args.limit is not None and args.limit < 1)
    ):
        p.error("请检查阈值、最短边、保留帧数和帧数上限")
    if (
        args.show
        and sys.platform.startswith("linux")
        and not (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY"))
    ):
        p.error("未发现图形会话，请移除 --show 以离线导出")
    return args


def read_video(cap):
    while True:
        ok, frame = cap.read()
        if not ok:
            return
        yield frame


def open_source(source, camera_size="1280x720", exposure=None, gain=None):
    if source == "hik":
        from armor.hik import HikCamera

        cap = HikCamera(10000 if exposure is None else exposure, 8 if gain is None else gain)
        return read_video(cap), 0, cap.fps, cap.model, cap
    if source == "demo":
        return demo.frames(), demo.COUNT, demo.FPS, "合成运动测试", None
    if not source.isdecimal():
        if not Path(source).is_file():
            raise ValueError(f"找不到文件 {source}")
        if cv.haveImageReader(source):
            frame = cv.imread(source)
            if frame is None:
                raise ValueError("图片解码失败")
            return (
                iter([frame]),
                1,
                0,
                "贴纸实拍" if Path(source).resolve() in (SAMPLE, SAMPLE7) else "单帧图像",
                None,
            )
    camera = source.isdecimal()
    cap = cv.VideoCapture(int(source) if camera else source)
    if not cap.isOpened():
        raise ValueError(f"无法打开输入 {source}")
    if camera:
        cap.set(cv.CAP_PROP_BUFFERSIZE, 1)
        width, height = map(int, camera_size.split("x"))
        cap.set(cv.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv.CAP_PROP_FRAME_HEIGHT, height)
    fps = cap.get(cv.CAP_PROP_FPS)
    total = 0 if camera else max(0, int(cap.get(cv.CAP_PROP_FRAME_COUNT)))
    title = "相机" if camera else "本地视频"
    if not camera and Path(source).resolve() == ROOT / "samples/board4-motion.mp4":
        title = "照片变换测试"
    return read_video(cap), total, fps if 1 <= fps <= 500 else 30, title, cap


class Video:
    def __init__(self, path, fps):
        try:
            import av
        except ImportError:
            self.av = None
            self.file = cv.VideoWriter(str(path), cv.VideoWriter_fourcc(*"mp4v"), fps, SIZE)
            if not self.file.isOpened():
                raise RuntimeError("无法初始化 MP4 输出")
            return
        self.av = av
        self.file = av.open(str(path), "w")
        self.stream = self.file.add_stream(
            "libx264", rate=Fraction(float(fps)).limit_denominator(1001)
        )
        self.stream.width, self.stream.height = SIZE
        self.stream.pix_fmt = "yuv420p"
        self.stream.options = {"preset": "veryfast", "crf": "17"}

    def write(self, a):
        if self.av is None:
            self.file.write(a)
        else:
            self.file.mux(self.stream.encode(self.av.VideoFrame.from_ndarray(a, format="bgr24")))

    def close(self):
        if self.av is None:
            self.file.release()
        else:
            self.file.mux(self.stream.encode())
            self.file.close()


def record(t):
    def branch(r):
        if t.missing or r is None:
            return None
        return dict(digit=r.digit, score=round(r.score, 5), corners=r.quad.tolist())

    return dict(
        id=t.id,
        team=t.last.team,
        digit=t.digit,
        center=t.center.tolist(),
        corners=t.quad.tolist(),
        predicted=bool(t.missing and not t.flow),
        led_corners=None if t.leds is None else t.leds.tolist(),
        status="local"
        if t.local
        else "flow"
        if t.flow
        else "predicted"
        if t.missing
        else "measured",
        grid4=None if t.missing else round(t.last.four_score, 4),
        grid7=None if t.missing else round(t.last.seven_score, 4),
        missing=t.missing,
        ten=t.observation.record() if getattr(t, "observation", None) else None,
        edge=branch(t.last.edge),
        net=branch(t.last.net),
    )


def main():
    args = parse()
    cv.setNumThreads(4)
    model = None if args.edge_only else args.model
    detector = Detector(args.threshold, args.min_side, args.team, model)
    tracker = Tracker(args.hold)
    live = args.source.isdecimal() or args.source == "hik"
    cap = None
    is_video = live or args.source == "demo" or not cv.haveImageReader(args.source)
    path = args.output
    if path is None and not (args.jsonl or args.show):
        path = ROOT / "runs" / ("preview.mp4" if is_video else "preview.png")
    if path and path.suffix.lower() not in ([".mp4"] if is_video else [".png", ".jpeg", ".jpg"]):
        raise ValueError("视频输出请使用 .mp4，图片输出请使用 .png 或 .jpg")
    if args.jsonl and args.jsonl.suffix.lower() != ".jsonl":
        raise ValueError("记录文件请使用 .jsonl")
    for dest in (path, args.jsonl):
        if dest:
            if dest.resolve() in (
                Path(args.source).resolve(),
                SAMPLE,
                SAMPLE7,
                ROOT / "samples/reference.png",
                MODEL,
                ROOT / "samples/board4.jpg",
                ROOT / "samples/motion.mp4",
                ROOT / "samples/board4-motion.mp4",
            ):
                raise ValueError("输出路径不能覆盖输入文件或内置样例")
            dest.parent.mkdir(exist_ok=True, parents=True)

    engine = vehicle = None
    v5 = args.view in ("rotor", "prediction")
    if v5:
        from armor.vehicle import Vehicle, FrameClock
        from armor.rotor_view import RotorView
        from armor.prediction_view import PredictionView
        clock = FrameClock()

    def create_view():
        if args.view == "prediction":
            return PredictionView(vehicle) if vehicle else None
        if args.view == "rotor":
            return RotorView(vehicle) if vehicle else None
        if args.view == "pose":
            view = PoseView()
            if engine:
                view.camera = engine.camera
            return view
        return CornerView(args.points) if args.view == "corners" else Dashboard()

    dashboard = create_view() if args.show or path else None
    output = log = None
    count = seen = 0
    timings = []
    paused = False
    next_report = 0.0
    try:
        frames, total, fps, title, cap = open_source(
            args.source, args.camera_size, args.exposure, args.gain
        )
        if args.source == "hik" and args.calib == HIK_CALIB:
            expected = json.loads(HIK_CALIB.read_text())["model"]
            if cap.model != expected:
                raise ValueError(f"当前相机为 {cap.model}，请用 --calib 指定对应标定文件")
        if v5 and args.source == "hik":
            cap.enable_timing()
        if args.jsonl:
            log = args.jsonl.open("w", encoding="utf8")
        if path and fps:
            output = Video(path, fps)
        if args.show:
            cv.namedWindow("RMU 2027", cv.WINDOW_NORMAL)
            cv.resizeWindow("RMU 2027", 1152, 648)
        began = perf_counter()
        for count, frame in enumerate(frames, 1):
            start = perf_counter()
            if args.bili_layout:
                h, w = frame.shape[:2]
                frame = frame[
                    round(86 * h / 490) : round(413 * h / 490),
                    round(23 * w / 872) : round(604 * w / 872),
                ]
            if engine is None:
                camera = Camera.create(
                    frame.shape[1::-1], args.span_mm, args.calib, default_span=args.default_span
                )
                if camera.calibrated:
                    print(
                        f"已载入标定 {args.calib} | fx={camera.K[0,0]:.2f} "
                        f"fy={camera.K[1,1]:.2f} | 畸变系数 {camera.D.size} 项",
                        flush=True,
                    )
                engine = PoseEngine(camera)
                if v5:
                    vehicle = Vehicle(camera, args.tilt_deg, motion=args.motion,
                                      horizon_s=args.forecast_ms / 1000)
                    if args.show or path:
                        dashboard = create_view()
                    version = "V5.1 移动中心" if vehicle.moving else "V5 固定轴"
                    if args.view == "prediction":
                        version = "V5.2 预测视图 / " + ("移动中心" if vehicle.moving else "固定轴")
                    print(f"{version} | +{vehicle.forecast_ms} ms | 四板 4/7/4/7 | 半径 {RADIUS_MM:g} mm | "
                          f"倾角 {args.tilt_deg:+g}° | {vehicle.hint} | R 重置", flush=True)
                if isinstance(dashboard, PoseView):
                    dashboard.camera = engine.camera
                print(
                    version if v5 else "V4",
                    frame.shape[1::-1],
                    "span",
                    engine.camera.span,
                    engine.camera.unit,
                    flush=True,
                )
            if v5:
                capture_time = clock.update(cap, live, start, fps)
            tick = perf_counter()
            det = detector(frame)
            if args.digit is not None:
                det = [item for item in det if item.digit in args.digit]
            tracks = tracker.step(det, frame)
            engine.step(frame, tracks)
            if v5:
                vehicle.step(capture_time, tracks)
                vehicle.preview.update(vehicle, frame.shape[1::-1])
            ms = 1000 * (perf_counter() - tick)
            timings.append(ms)
            seen += len(det)
            if args.source == "hik" and start >= next_report:
                sample = frame[::12, ::12]
                gray = cv.cvtColor(sample, cv.COLOR_BGR2GRAY)
                p99 = float(np.percentile(gray, 99))
                print(
                    f"海康 #{count} | 平均亮度 {gray.mean():.1f} | P99 {p99:.0f} | "
                    f"累计检出 {seen} 块次 | 本帧位姿 {sum(bool(t.observation and t.observation.pose) for t in tracks)}",
                    flush=True,
                )
                if v5 and vehicle.moving:
                    info = vehicle.record()
                    print(f"{version} {vehicle.hint} | 轴心 mm {info['axis_center_mm']} | "
                          f"速度 mm/s {info['velocity_mm_s']} | 时钟 {clock.source}", flush=True)
                elif v5:
                    print(f"V5 {vehicle.hint} | 有效位置 {vehicle.positions} | 横向跨度 "
                          f"{vehicle.spread} mm | 时钟 {clock.source}", flush=True)
                next_report = start + 5
            if log:
                data = dict(
                    frame=count,
                    width=frame.shape[1],
                    height=frame.shape[0],
                    ms=round(ms, 3),
                    tracks=[record(t) for t in tracks],
                    calibrated=engine.camera.calibrated,
                    unit=engine.camera.unit,
                    span=engine.camera.span.tolist(),
                    K=engine.camera.K.tolist(),
                    dist=engine.camera.D.tolist(),
                )
                if v5:
                    data.update(capture_s=capture_time, clock=clock.source,
                                camera_frame=getattr(cap, "frame_number", None),
                                device_ticks=getattr(cap, "ticks", None),
                                tick_hz=getattr(cap, "tick_hz", None),
                                vehicle=vehicle.record(), preview=vehicle.preview.record())
                log.write(json.dumps(data, separators=(",", ":")) + "\n")
                if count % 8 == 0:
                    log.flush()
            if dashboard:
                if v5 and isinstance(dashboard, (RotorView, PredictionView)) and args.source == "hik":
                    dashboard.settings = f"{cap.exposure:.0f} µs    {cap.gain:.1f} dB"
                if isinstance(dashboard, PoseView) and args.source == "hik":
                    dashboard.hik_settings = f"{cap.exposure:.0f} µs    {cap.gain:.1f} dB"
                if isinstance(dashboard, PoseView) and args.seconds:
                    dashboard.remaining = max(0, args.seconds - int(start - began))
                image = dashboard.render(frame, tracks, count, total, ms, title, args.edge_only)
                if output:
                    output.write(image)
                elif path and not cv.imwrite(str(path), image):
                    raise RuntimeError(f"写入失败 {path}")
            if args.show:
                cv.imshow("RMU 2027", image)
                delay = max(1, round(1000 * (1 / fps - (perf_counter() - start)))) if fps else 0
                if live:
                    delay = 1
                while True:
                    key = (
                        cv.waitKey(50 if paused else (50 if args.seconds and not fps else delay))
                        & 255
                    )
                    if args.seconds and perf_counter() - began >= args.seconds:
                        key = 27
                    if (
                        key == 255
                        and paused
                        and cv.getWindowProperty("RMU 2027", cv.WND_PROP_VISIBLE) < 1
                    ):
                        key = 27
                    if key == 255 and paused:
                        continue
                    if v5 and key in (ord("r"), ord("R")):
                        vehicle.reset()
                        tracker = Tracker(args.hold)
                        engine = PoseEngine(camera)
                        print(f"已重置 | {vehicle.hint}", flush=True)
                        key = ord("6") if args.view == "prediction" else ord("5")
                    if key in (ord("c"), ord("p"), ord("v")) or (v5 and key in (ord("5"), ord("6"))):
                        if key == ord("c") and args.view == "corners":
                            args.points = "auto" if args.points == "lines" else "lines"
                        args.view = {ord("c"): "corners", ord("p"): "pose", ord("v"): "compare",
                                     ord("5"): "rotor", ord("6"): "prediction"}[key]
                        dashboard = create_view()
                        cv.imshow(
                            "RMU 2027",
                            dashboard.render(
                                frame, tracks, count, total, ms, title, args.edge_only
                            ),
                        )
                        if paused or not fps:
                            continue
                    if key == ord("s"):
                        dest = ROOT / "runs" / f"raw_{time_ns()}.png"
                        dest.parent.mkdir(exist_ok=True, parents=True)
                        print(dest if cv.imwrite(str(dest), frame) else "保存失败", flush=True)
                        if paused or not fps:
                            continue
                    if key == 32 and fps:
                        paused = not paused
                        continue
                    break
                if (
                    key in (27, ord("q"))
                    or cv.getWindowProperty("RMU 2027", cv.WND_PROP_VISIBLE) < 1
                ):
                    break
            if args.seconds and perf_counter() - began >= args.seconds:
                break
            if args.limit and count >= args.limit:
                break
    finally:
        if cap is not None:
            cap.release()
        if log:
            log.close()
        if output:
            output.close()
        if args.show:
            cv.destroyAllWindows()
    if not count:
        raise RuntimeError("没有读到有效帧")
    print(f"{count} 帧 | 检出 {seen} 块次 | 检测、跟踪和位姿中位耗时 {np.median(timings):.2f} ms")
    if not fps:
        for t in tracks:
            print(
                f"#{t.id:02d} {t.last.team} {t.digit} | 边线交点 {np.round(t.quad.astype(float),2).tolist()}"
            )
            if t.leds is not None:
                print("切角灯点", np.round(t.leds.astype(float), 2).tolist())
    for dest in (path, args.jsonl):
        if dest:
            print(dest.resolve())


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, cv.error) as exc:
        sys.exit(f"错误：{exc}")
