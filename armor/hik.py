"""Hikrobot USB3 Vision input. Only load the MVS Python bindings on demand."""
import ctypes as ct
import os
import sys
from time import perf_counter_ns
from contextlib import ExitStack
from pathlib import Path
import numpy as np


def load_sdk():
    root = Path(os.getenv("MVCAM_SDK_PATH") or "/opt/MVS")
    os.environ.setdefault("MVCAM_COMMON_RUNENV", str(root / "lib"))
    bindings = root / "Samples" / str(ct.sizeof(ct.c_void_p) * 8) / "Python" / "MvImport"
    sys.path.insert(0, str(bindings))
    try:
        import MvCameraControl_class as sdk
    except (ImportError, OSError) as exc:
        raise RuntimeError(f"MVS 加载失败，请检查 {bindings} 和 MVCAM_COMMON_RUNENV。{exc}") from exc
    finally:
        sys.path.pop(0)
    return sdk


def check(code, action):
    if code:
        raise RuntimeError(f"海康 MVS {action}失败 (0x{code:08X})")


class HikCamera:
    def __init__(self, exposure, gain):
        self.cleanup = ExitStack()
        sdk = self.sdk = load_sdk()
        try:
            check(sdk.MvCamera.MV_CC_Initialize(), "初始化")
            self.cleanup.callback(sdk.MvCamera.MV_CC_Finalize)
            devices = sdk.MV_CC_DEVICE_INFO_LIST()
            check(sdk.MvCamera.MV_CC_EnumDevices(sdk.MV_USB_DEVICE, devices), "USB 枚举")
            if devices.nDeviceNum != 1:
                raise RuntimeError(f"MVS 检出 {devices.nDeviceNum} 台 USB 相机，请只连接一台")
            info = devices.pDeviceInfo[0].contents
            model = bytes(info.SpecialInfo.stUsb3VInfo.chModelName).split(b"\0")[0]
            self.model = model.decode("ascii", errors="replace")
            cam = self.cam = sdk.MvCamera()
            check(cam.MV_CC_CreateHandle(info), "创建句柄")
            self.cleanup.callback(cam.MV_CC_DestroyHandle)
            check(cam.MV_CC_OpenDevice(), "打开相机（请确认 MVS 客户端未占用）")
            self.cleanup.callback(cam.MV_CC_CloseDevice)
            for key, value in [
                ("TriggerMode", sdk.MV_TRIGGER_MODE_OFF),
                ("AcquisitionMode", sdk.MV_ACQ_MODE_CONTINUOUS),
                ("ExposureAuto", sdk.MV_EXPOSURE_AUTO_MODE_OFF),
                ("GainAuto", sdk.MV_GAIN_MODE_OFF),
            ]:
                check(cam.MV_CC_SetEnumValue(key, value), key)
            self.exposure = self.manual("ExposureTime", exposure)
            self.gain = self.manual("Gain", gain)
            rate = sdk.MVCC_FLOATVALUE()
            status = cam.MV_CC_GetFloatValue("ResultingFrameRate", rate)
            self.fps = rate.fCurValue if not status and rate.fCurValue > 0 else 30.0
            check(cam.MV_CC_SetGrabStrategy(sdk.MV_GrabStrategy_LatestImagesOnly), "最新帧模式")
            check(cam.MV_CC_StartGrabbing(), "启动采集")
            self.cleanup.callback(cam.MV_CC_StopGrabbing)
            print(
                f"海康 {self.model} | 回读 ExposureTime={self.exposure:.2f} us "
                f"Gain={self.gain:.3f} dB",
                flush=True,
            )
        except BaseException:
            self.release()
            raise

    def manual(self, key, requested):
        value = self.sdk.MVCC_FLOATVALUE()
        check(self.cam.MV_CC_GetFloatValue(key, value), f"读取 {key} 范围")
        if not value.fMin <= requested <= value.fMax:
            raise ValueError(f"{key}={requested} 超出范围 [{value.fMin}, {value.fMax}]")
        check(self.cam.MV_CC_SetFloatValue(key, requested), f"设置 {key}")
        check(self.cam.MV_CC_GetFloatValue(key, value), f"回读 {key}")
        return value.fCurValue

    def enable_timing(self):
        # Some USB models don't expose a tick frequency. Never guess the tick unit.
        self.tick_hz = 0
        if hasattr(self.cam, "MV_CC_GetIntValueEx") and hasattr(self.sdk, "MVCC_INTVALUE_EX"):
            value = self.sdk.MVCC_INTVALUE_EX()
            for name in ("TimestampTickFrequency", "GevTimestampTickFrequency"):
                if not self.cam.MV_CC_GetIntValueEx(name, value) and value.nCurValue > 0:
                    self.tick_hz = int(value.nCurValue)
                    break
        print(f"V5 设备时钟 {self.tick_hz} Hz" if self.tick_hz else
              "V5 设备时钟频率不可用，使用取帧单调时钟", flush=True)

    def read(self):
        sdk = self.sdk
        frame = sdk.MV_FRAME_OUT()
        check(self.cam.MV_CC_GetImageBuffer(frame, 1500), "取帧")
        try:
            self.arrival_ns = perf_counter_ns()
            info = frame.stFrameInfo
            if hasattr(self, "tick_hz"):
                self.frame_number = int(info.nFrameNum)
                self.ticks = (int(info.nDevTimeStampHigh) << 32) | int(info.nDevTimeStampLow)
            if not frame.pBufAddr or not info.nWidth or not info.nHeight:
                raise RuntimeError("海康相机返回空帧")
            # Own the BGR buffer before returning the SDK's acquisition buffer.
            bgr = np.empty((info.nHeight, info.nWidth, 3), dtype=np.uint8)
            if info.enPixelType == sdk.PixelType_Gvsp_BGR8_Packed:
                if info.nFrameLen < bgr.nbytes:
                    raise RuntimeError("海康 BGR 图像不完整")
                ct.memmove(bgr.ctypes.data, frame.pBufAddr, bgr.nbytes)
            else:
                conv = sdk.MV_CC_PIXEL_CONVERT_PARAM_EX()
                conv.nWidth, conv.nHeight = info.nWidth, info.nHeight
                conv.pSrcData = frame.pBufAddr
                conv.nSrcDataLen = info.nFrameLen
                conv.enSrcPixelType = info.enPixelType
                conv.enDstPixelType = sdk.PixelType_Gvsp_BGR8_Packed
                conv.pDstBuffer = bgr.ctypes.data_as(ct.POINTER(ct.c_ubyte))
                conv.nDstBufferSize = bgr.nbytes
                check(self.cam.MV_CC_ConvertPixelTypeEx(conv), "BGR 转换")
                if conv.nDstLen != bgr.nbytes:
                    raise RuntimeError("海康图像转换长度异常")
            return True, bgr
        finally:
            check(self.cam.MV_CC_FreeImageBuffer(frame), "归还图像缓存")

    def release(self):
        self.cleanup.close()
