# RoboMaster 2027 装甲板识别与跟踪 · V4 / V5.2

用单目相机识别红蓝装甲板、保持跟踪 ID，并从可见灯珠解算每块板的三维位姿。支持本地图片、视频、普通摄像头和海康 USB3 Vision 工业相机。随仓库提供 ONNX 权重和离线样例，CPU 即可运行。

**红 4 和红 7 可以同时识别。** 两个相机脚本默认使用 `--digit 4,7`。左侧主画面分别标出板号和跟踪 ID，右侧放大当前选中的轨迹。通过 `./run-hik.sh --digit 7` 或 `./run-v4.sh --digit 4` 可单独查看一块板。

![4 号与 7 号贴纸同框模拟，分别标注关键点和跟踪 ID](docs/pair.png)

![红色 4 号板旋转、局部遮挡和完全遮挡时的关键点跟踪与位姿显示](docs/pose.gif)

*上图由 4 号贴纸样本生成。右侧灯列被遮挡时，2、3、9 号点显示灰叉，其余 7 点仍能解算位姿。[查看这一帧的高清图](docs/occlusion.png)*

[快速开始](#快速开始) · [接入相机](#接入相机) · [标定与尺寸](#标定与尺寸) · [读取结果](#读取结果) · [验证与训练](#验证与训练)

## 快速开始

推荐 Ubuntu、Python 3.10 或 3.11。以下步骤可在没有相机和桌面窗口的环境中完成。

```bash
git clone https://github.com/521Azusa/rm_armor_2027.git
cd rm_armor_2027
sudo apt install python3-venv fonts-noto-cjk
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

# 生成一帧可视化结果和对应的检测数据
./run.sh samples/board4.png -o runs/pose.png --jsonl runs/pose.jsonl
```

打开 `runs/pose.png` 查看十点标注。想复现页首的运动与遮挡过程，可运行以下命令。

```bash
mkdir -p runs
.venv/bin/python tools/pose_check.py -o runs/check.mp4
```

有图形桌面时，也可以直接试用以下入口。

| 想看什么 | 命令 |
| --- | --- |
| 红 4 的关键点与位姿 | `./run.sh --show` |
| 红 7 的关键点与位姿 | `./run.sh samples/board7.png --show` |
| 透视变化和短时遮挡下的跟踪 | `./run.sh samples/board4-motion.mp4 --show` |
| 红蓝双目标与两种检测分支 | `./run.sh demo --view compare --show` |
| 自己的视频，只运行传统视觉 | `./run.sh video.mp4 --edge-only --show` |

启动脚本按顺序选用 `ARMOR_PYTHON`、项目的 `.venv/bin/python`、系统的 `/usr/bin/python3`。如果中文字体在其他位置，请将 `ARMOR_FONT` 设为支持中文的字体文件路径。运行 `./run.sh --help` 查看全部参数。

## 接入相机

### V5.2 单板预测与同步放大

运行 `./run-v5.2.sh` 打开海康预测视图。按 **5** 查看整车俯视图，按 **6** 看单板预测，两种视图共享跟踪状态。原来的 `./run-v5.1.sh` 仍默认打开俯视图。**P** 查看单板 PnP，**R** 清空跟踪，**Q** 退出。

| 用途 | 命令 |
| --- | --- |
| 默认外推 100 ms | `./run-v5.2.sh` |
| 改为 150 ms，两个视图同步生效 | `./run-v5.2.sh --forecast-ms 150` |
| 使用 V5 固定转轴 | `./run-v5.2.sh --motion fixed` |
| 离线复现贴纸仿真 | `python3 tools/moving_check.py --view prediction -o runs/prediction.mp4` |

主画面和右上角使用同一帧原图。白点是当前板心，红色虚线是同一板位在平移和自转下的预估轨迹，红圈是轨迹终点。实线框表示当帧有观测，黄色虚线框表示模型推算，四色点为灯框的投影角点。局部视图默认以主画面的 1.8 倍显示，位移较大或近距离时会缩小以容纳整条轨迹。

优先放大当帧投影面积较大的可见板。两板同时出现时，另一块板的面积需大出 18% 才切换，以减少抖动。TRACK 表示可以显示轨迹，HOLD 表示暂无有效观测、运动估计尚未稳定或轨迹越界，WAIT 表示等待建模或重锁。状态仅描述视觉预测的可用性。遮挡时会隐藏预测标记。距离为相机光心到当前板心的估计直线距离，重投影 RMS 衡量当帧拟合误差，未来位置误差需要另行验证。

`--forecast-ms` 支持 20–300 的整数，起点是当前帧采集时刻。沿用 V5.1 匀速平移与匀角速度外推，预测越远，越容易受到急停和变向影响。使用 `--jsonl` 时，顶层 preview 包含显示状态、板位和原图轨迹 path_px。轨迹包含等时间间隔的 17 个点，无可用轨迹时为 null。完整四板数据仍在 vehicle 中。

### V5.1 移动靶车

固定海康相机，运行 `./run-v5.1.sh`。靶车可以直接边平移边转。让一块板清晰入镜，若正视时迟迟没有锁定，稍微转动车体让相机看见斜面或相邻两块板。首次获得明确位姿后自动建模，无需先原地转一圈。

| 场景 | 命令 |
| --- | --- |
| 默认移动中心，保留原启动命令 | `./run-v5.sh` |
| 带时间戳的本地跟踪日志 | `./run-v5.1.sh --jsonl "runs/v51-$(date +%Y%m%d-%H%M%S).jsonl"` |
| 板面朝下 15° | `./run-v5.1.sh --tilt-deg -15` |
| 原地慢转采样，使用 V5 固定轴 | `./run-v5.sh --motion fixed` |
| V4 单板位姿 | `./run-hik.sh` |
| 无相机验证移动跟踪 | `python3 tools/moving_check.py -o runs/moving.mp4` |

默认识别红色 4、7、4、7 四板，半径 262 mm，灯框中心距 105 × 93 mm，板面仰角暂按 15°，曝光 10000 µs，增益 8 dB。绿框表示当帧有观测，蓝框表示推算，白圈标出轴心，白箭头和金色十字表示未来 100 ms 内的轴心位移和预测板心。按 R 重置跟踪，P 查看单板位姿，5 返回整车，Q 退出。[查看模型与实测说明](docs/v5-design.md)

### 普通摄像头

```bash
./run-v4.sh
# 选择其他设备，关闭编号过滤，同时搜索红蓝两队
./run.sh 1 --show --camera-size 1280x720 --team both
```

`run-v4.sh` 打开 0 号设备，请求 640 × 480，筛选红 4、红 7。`--digit 4` 只保留识别为 4 的结果。排查漏检时可先去掉编号过滤，例如 `./run.sh 0 --show --team red`。

### 海康 USB3 Vision

在 Linux 上安装海康 MVS SDK 和配套 Python 示例，连接一台 USB 工业相机，关闭占用设备的 MVS 取流窗口。程序通过 [MVS 适配器](armor/hik.py) 读取最新帧并转换为 BGR。普通摄像头和离线模式无需 MVS。

```bash
./run-hik.sh
# 指定曝光、增益和运行时长
./run-hik.sh --exposure 10000 --gain 8.0 --seconds 60
```

| 测试设备 | 配置 |
| --- | --- |
| 相机 | Hikrobot MV-CS016-10UC，1440 × 1080，BayerRG8 |
| 采集 | 连续采集，手动曝光 10000 µs，增益 8.0 dB |
| 目标 | 红 4 和红 7，共用 105 × 93 mm 灯框中心距 |

MVS 默认安装路径为 `/opt/MVS`。自定义安装时检查 `MVCAM_SDK_PATH` 和 `MVCAM_COMMON_RUNENV`，确保 SDK 下有 `Samples/64/Python/MvImport`。若画面过暗，先看窗口中的曝光和增益回读值，再检查光圈、现场照明和终端亮度统计。

### 窗口操作

| 按键 | 功能 |
| --- | --- |
| `P` | 十点定位、局部放大和 PnP 位姿 |
| `C` | 四角视图，再按一次切换切角灯点与边线交点 |
| `V` | 并排对比传统视觉与 ONNX 分支 |
| 空格 / `N` | 暂停或继续 / 暂停时前进一帧 |
| `S` | 把当前原始帧保存至 `runs/raw_*.png` |
| `Q` / Esc | 退出并释放相机 |

## 标定与尺寸

**换相机或镜头后，先替换标定文件。** `hik` 输入默认加载 [测试设备的标定](config/mv-cs016-10uc.json)。它来自一套特定的相机与镜头组合。型号和分辨率相同也可能有不同的内参。该次标定使用 51 张棋盘格照片，重投影 RMS 为 0.2039 px。

```bash
./run-hik.sh --calib config/camera.local.json --span-mm 105 93
./run-v4.sh --calib config/webcam.local.json --span-mm 105 93
```

- 标定 JSON 需要 `size`（原始图像宽、高）、`K`（3 × 3 内参矩阵）和 `dist`（OpenCV 针孔模型畸变系数）。分辨率必须与输入一致。程序在求解和重投影中使用畸变参数，请传入原始画面。
- `--span-mm` 按宽、高填写。宽度量左右竖列灯珠的中心线间距，高度量上下横排灯珠的中心线间距。切角无需扣除。优先采用命令行参数，其次使用标定 JSON 中的 `span_mm`。
- 相机、红 4 和红 7 样例及指定过滤 4 或 7 的输入默认使用 105 × 93 mm。此值来自 4 号板实测，7 号暂按同尺寸处理。若实际尺寸不同，单测 7 号时可用 `--digit 7 --span-mm 宽度 高度` 覆盖。当前同一画面内各板共用一套尺寸。其他输入未指定尺寸时以板宽为单位。缺少标定时会显示“焦距估算”，此时距离和角度只供调试。

### 十个点怎么编号

以数字正向为基准，编号跟随板面旋转。当前布局取自 18 列 × 16 行的测试贴纸，实际点阵屏需要核对灯珠排列和尺寸。

```text
     0 ── 4 ───────── 7 ── 3
   ╱                         ╲
  8             4             9
   ╲                         ╱
     1 ── 5 ───────── 6 ── 2
```

上下排取网格列 1、4、13、16（从 0 开始），两侧中点由相邻两颗灯珠求均值。灰叉代表被剔除的点，可能源于遮挡、出画、模糊或几何残差过大。白框显示重投影，红、绿箭头沿板面向右、向下，青色箭头指向板面外侧。

## 读取结果

```bash
./run.sh samples/board4-motion.mp4 --digit 4 --jsonl runs/tracks.jsonl -o runs/tracks.mp4
```

每行 JSON 对应一帧。只传 `--jsonl` 可跳过渲染。读取位姿前先检查 `ten` 和 `pose`，无可靠观测时它们可能为 `null`。

```python
import json

with open("runs/tracks.jsonl", encoding="utf-8") as stream:
    for line in stream:
        frame = json.loads(line)
        for track in frame["tracks"]:
            obs = track.get("ten") or {}
            pose = obs.get("pose")
            if pose:
                z = pose["translation"][2]
                print(frame["frame"], track["id"], z, frame["unit"], obs["valid_ids"])
```

| 数据 | 含义 |
| --- | --- |
| `id` / `digit` | 跟踪 ID / 板面数字，同号板可以有不同 ID |
| `status` | `measured` 直接检测、`local` 局部复检、`flow` 光流续跟、`predicted` 暂时保留轨迹 |
| `ten.points_px` / `valid_ids` / `rejected_ids` | 输入图像像素坐标、通过检查的点和被剔除的点 |
| `pose.translation` | 板中心在相机坐标系的位置，X 向右、Y 向下、Z 沿光轴向前 |
| `pose.yaw_pitch_roll_deg` / `ambiguous` | 偏航、俯仰、滚转角，以及平面朝向是否有歧义 |
| `pose.rms_px` | 有效点的重投影均方根误差，单位为像素，不能直接换算为测距误差 |

## 实现与限制

1. [检测](armor/detect.py) 从颜色和边框提取候选，用模板与 ONNX 判断数字。[贴纸复检](armor/print_panel.py) 额外检查 4 和 7 的点阵。两个模板共享灯框，分别验证笔画分布和旋转方向。原 ONNX 保持不变，组合识别结果见 `digit`，点阵分数见 `grid4` 和 `grid7`。
2. [跟踪](armor/tracker.py) 使用匈牙利匹配、速度估计和双向光流维持 ID。默认保留丢失轨迹 6 帧，可用 `--hold` 调整。
3. [位姿](armor/pose.py) 在每帧重新测量灯珠，检查亮度、色差和几何一致性。至少需要 5 个空间分布充分的点。IPPE 生成候选解，LM 细化后按重投影误差和历史朝向筛选。
4. [局部恢复](armor/pose_recovery.py) 在外框受遮挡时寻找仍然可见的点。朝向突变时可能待下一帧确认。首次入画便大面积遮挡时仍可能漏检。

V4 分别跟踪可见装甲板，目前不包含整车四板建模和背面板位预测。

## 验证与训练

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python tools/pose_check.py
.venv/bin/python tools/print_check.py
.venv/bin/python tools/pose_check.py --digit 7
.venv/bin/python tools/print_check.py --digit 7
```

[位姿回归测试](tools/pose_check.py) 分别使用 4 号、7 号贴纸，在已知内参下各生成 180 帧序列。两组在下表的检查项上结果一致，帧数按每组计算。

| 场景 | 检查项 | 通过帧数 |
| --- | --- | ---: |
| 完整可见 | 10 点全部有效且输出位姿 | 156 / 156 |
| 遮挡右侧灯列 | 剔除 2、3、9 号点且输出位姿 | 18 / 18 |
| 全部遮挡 | 停止输出位姿 | 6 / 6 |

[贴纸测试](tools/print_check.py) 扫描不同尺寸、倾斜、旋转和亮度组合，4 号通过 102 / 120 组，7 号通过 104 / 120 组。失败集中在板高 32 或 56 像素的样例。以上数据描述合成测试的表现，实拍效果还受光照、运动模糊和镜头影响。

<details>
<summary>重新训练数字识别网络</summary>

[预训练权重](models/panel.onnx) 接收 48 × 48 候选区域，输出数字 0–9、拒识类别和四角偏移。训练数据由 [合成器](armor/synthetic.py) 生成。只有重新训练时需要安装 PyTorch 和 ONNX。下面的命令保留原权重。

```bash
.venv/bin/python -m pip install torch==2.4.0 onnx
.venv/bin/python train.py --steps 2400 --output models/retrained.onnx
./run.sh demo --view compare --model models/retrained.onnx --show
```

</details>

## 样例与参考

- [红 7 样例](samples/board7.png) 来自测试贴纸照片的板面区域。
- [红 4 样例](samples/board4.png) 保留了贴纸的像素位置，背景已移除。运动序列由样例变换生成。
- [红 1 回归样例](samples/reference.png) 取自 Harkerbest 的 [B 站演示截图](https://www.bilibili.com/video/BV1sL22zrEkM/)，该演示也为对比视图提供了排版参考。
