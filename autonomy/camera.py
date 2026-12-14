from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

try:
    import depthai as dai
except ImportError:  # pragma: no cover - depends on local hardware
    dai = None


def _resolve_dai_attr(*candidates):
    # DepthAI changed several class locations between major versions.
    # Resolve the first available attribute so the same code can run on both APIs.
    for candidate in candidates:
        current = dai
        found = True
        for part in candidate.split("."):
            if not hasattr(current, part):
                found = False
                break
            current = getattr(current, part)
        if found:
            return current
    raise AttributeError(f"Unable to resolve any of: {candidates}")


@dataclass
class CameraFrame:
    rgb: np.ndarray
    depth: Optional[np.ndarray]
    timestamp: float
    source: str


class CameraManager:
    def __init__(
        self,
        source: str = "oak",
        width: int = 640,
        height: int = 400,
        usb_index: int = 0,
        video_path: Optional[str] = None,
        enable_depth: bool = True,
    ):
        self.source = source
        self.width = width
        self.height = height
        self.usb_index = usb_index
        self.video_path = video_path
        self.enable_depth = enable_depth and source == "oak"

        self.device = None
        self.pipeline = None
        self.rgb_queue = None
        self.depth_queue = None
        self.capture = None

    def start(self):
        # Keep camera source selection in one place so the rest of the stack
        # always consumes the same CameraFrame interface.
        if self.source == "oak":
            self._start_oak()
        elif self.source == "usb":
            self._start_usb()
        elif self.source == "video":
            self._start_video()
        else:
            raise ValueError(f"Unsupported camera source: {self.source}")

    def stop(self):
        if self.capture is not None:
            self.capture.release()
            self.capture = None

        if self.pipeline is not None and hasattr(self.pipeline, "stop"):
            try:
                self.pipeline.stop()
            except Exception:
                pass
            self.pipeline = None

        if self.device is not None:
            self.device.close()
            self.device = None

    def read(self) -> CameraFrame:
        if self.source == "oak":
            return self._read_oak()
        if self.source == "video":
            return self._read_video()
        return self._read_usb()

    def _start_usb(self):
        self.capture = cv2.VideoCapture(self.usb_index)
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        if not self.capture.isOpened():
            raise RuntimeError(f"Unable to open USB camera index {self.usb_index}")

    def _start_video(self):
        if not self.video_path:
            raise RuntimeError("Video source selected but no --video-path was provided")
        self.capture = cv2.VideoCapture(self.video_path)
        if not self.capture.isOpened():
            raise RuntimeError(f"Unable to open video file: {self.video_path}")

    def _start_oak(self):  # pragma: no cover - depends on local hardware
        if dai is None:
            raise RuntimeError("depthai is not installed, cannot use OAK camera")

        # Prefer the older XLink-based graph when available, otherwise fall back
        # to the newer DepthAI v3 API.
        has_xlink = hasattr(getattr(dai, "node", object()), "XLinkOut") or hasattr(dai, "XLinkOut")
        if has_xlink:
            self._start_oak_v2()
        else:
            self._start_oak_v3()

    def _start_oak_v2(self):  # pragma: no cover - depends on local hardware
        color_camera_cls = _resolve_dai_attr("node.ColorCamera", "ColorCamera")
        mono_camera_cls = _resolve_dai_attr("node.MonoCamera", "MonoCamera")
        stereo_depth_cls = _resolve_dai_attr("node.StereoDepth", "StereoDepth")
        xlink_out_cls = _resolve_dai_attr("node.XLinkOut", "XLinkOut")

        pipeline = dai.Pipeline()
        self.pipeline = pipeline

        rgb_cam = pipeline.create(color_camera_cls)
        rgb_cam.setPreviewSize(self.width, self.height)
        rgb_cam.setInterleaved(False)
        rgb_cam.setColorOrder(dai.ColorCameraProperties.ColorOrder.BGR)

        xout_rgb = pipeline.create(xlink_out_cls)
        xout_rgb.setStreamName("rgb")
        rgb_cam.preview.link(xout_rgb.input)

        if self.enable_depth:
            mono_left = pipeline.create(mono_camera_cls)
            mono_right = pipeline.create(mono_camera_cls)
            stereo = pipeline.create(stereo_depth_cls)
            xout_depth = pipeline.create(xlink_out_cls)

            mono_left.setResolution(dai.MonoCameraProperties.SensorResolution.THE_400_P)
            mono_right.setResolution(dai.MonoCameraProperties.SensorResolution.THE_400_P)
            mono_left.setBoardSocket(dai.CameraBoardSocket.LEFT)
            mono_right.setBoardSocket(dai.CameraBoardSocket.RIGHT)

            preset_mode = _resolve_dai_attr(
                "node.StereoDepth.PresetMode.HIGH_DENSITY",
                "StereoDepth.PresetMode.HIGH_DENSITY",
            )
            stereo.setDefaultProfilePreset(preset_mode)
            stereo.setDepthAlign(dai.CameraBoardSocket.RGB)
            # Force the aligned depth map to match the RGB preview dimensions so
            # downstream ROI logic can use pixel coordinates directly.
            stereo.setOutputSize(self.width, self.height)

            mono_left.out.link(stereo.left)
            mono_right.out.link(stereo.right)

            xout_depth.setStreamName("depth")
            stereo.depth.link(xout_depth.input)

        self.device = dai.Device(pipeline, maxUsbSpeed=dai.UsbSpeed.HIGH)
        self.rgb_queue = self.device.getOutputQueue("rgb", maxSize=1, blocking=False)
        if self.enable_depth:
            self.depth_queue = self.device.getOutputQueue("depth", maxSize=1, blocking=False)

    def _start_oak_v3(self):  # pragma: no cover - depends on local hardware
        camera_cls = _resolve_dai_attr("node.Camera", "Camera")
        stereo_depth_cls = _resolve_dai_attr("node.StereoDepth", "StereoDepth")

        pipeline = dai.Pipeline()
        self.pipeline = pipeline

        rgb_cam = pipeline.create(camera_cls).build()
        rgb_type = _resolve_dai_attr("ImgFrame.Type.BGR888p")
        self.rgb_queue = rgb_cam.requestOutput(
            size=(self.width, self.height),
            type=rgb_type,
        ).createOutputQueue()

        if self.enable_depth:
            mono_left = pipeline.create(camera_cls).build(dai.CameraBoardSocket.CAM_B)
            mono_right = pipeline.create(camera_cls).build(dai.CameraBoardSocket.CAM_C)
            stereo = pipeline.create(stereo_depth_cls)

            mono_left.requestFullResolutionOutput().link(stereo.left)
            mono_right.requestFullResolutionOutput().link(stereo.right)

            if hasattr(stereo, "setDepthAlign"):
                stereo.setDepthAlign(dai.CameraBoardSocket.CAM_A)
            if hasattr(stereo, "setOutputSize"):
                stereo.setOutputSize(self.width, self.height)

            self.depth_queue = stereo.depth.createOutputQueue()

        pipeline.start()

    def _read_usb(self) -> CameraFrame:
        ok, frame = self.capture.read()
        if not ok or frame is None:
            raise RuntimeError("Failed to read frame from USB camera")

        resized = cv2.resize(frame, (self.width, self.height))
        return CameraFrame(
            rgb=resized,
            depth=None,
            timestamp=time.time(),
            source="usb",
        )

    def _read_video(self) -> CameraFrame:
        ok, frame = self.capture.read()
        if not ok or frame is None:
            raise EOFError("Reached end of video")

        resized = cv2.resize(frame, (self.width, self.height))
        return CameraFrame(
            rgb=resized,
            depth=None,
            timestamp=time.time(),
            source="video",
        )

    def _read_oak(self) -> CameraFrame:  # pragma: no cover - depends on local hardware
        rgb_packet = self.rgb_queue.get()
        rgb_frame = rgb_packet.getCvFrame()

        depth_frame = None
        if self.depth_queue is not None:
            # Depth is optional. Use tryGet so RGB streaming is not blocked when
            # a depth packet is delayed or temporarily unavailable.
            depth_packet = self.depth_queue.tryGet()
            if depth_packet is not None:
                depth_frame = depth_packet.getFrame()

        return CameraFrame(
            rgb=rgb_frame,
            depth=depth_frame,
            timestamp=time.time(),
            source="oak",
        )
