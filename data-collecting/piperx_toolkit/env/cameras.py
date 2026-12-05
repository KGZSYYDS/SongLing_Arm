from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np


def load_realsense():
    """Load pyrealsense2 from the active Python environment (with optional legacy Windows fallback)."""
    packages = Path(__file__).resolve().parents[3] / "librealsense" / "tools" / "realsense-preview" / ".packages"
    if sys.platform == "win32" and packages.is_dir() and str(packages) not in sys.path:
        sys.path.insert(0, str(packages))
    import pyrealsense2 as rs

    if not hasattr(rs, "pipeline"):
        raise ImportError(f"Cannot load pyrealsense2 from {packages} or the Python environment")
    return rs

CameraBackend = Literal["mock", "opencv", "realsense"]


@dataclass
class CameraConfig:
    name: str
    backend: CameraBackend = "mock"
    device: int | str = 0
    width: int = 640
    height: int = 480
    fps: int = 30


class BaseCamera:
    def connect(self) -> None:
        raise NotImplementedError

    def read(self) -> np.ndarray:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError


class MockCamera(BaseCamera):
    def __init__(self, config: CameraConfig):
        self.config = config
        self.connected = False

    def connect(self) -> None:
        self.connected = True

    def read(self) -> np.ndarray:
        h, w = self.config.height, self.config.width
        x = np.linspace(0, 255, w, dtype=np.uint8)
        y = np.linspace(0, 255, h, dtype=np.uint8)[:, None]
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        frame[..., 0] = x[None, :]
        frame[..., 1] = y
        frame[..., 2] = int(time.time() * 10) % 255
        return frame

    def close(self) -> None:
        self.connected = False


class OpenCVCamera(BaseCamera):
    def __init__(self, config: CameraConfig):
        self.config = config
        self.cap = None

    def connect(self) -> None:
        import cv2

        self.cap = cv2.VideoCapture(self.config.device)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open camera {self.config.name}: {self.config.device}")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.height)
        self.cap.set(cv2.CAP_PROP_FPS, self.config.fps)

    def read(self) -> np.ndarray:
        if self.cap is None:
            raise RuntimeError(f"Camera {self.config.name} is not connected")
        import cv2

        ok, frame_bgr = self.cap.read()
        if not ok or frame_bgr is None:
            raise RuntimeError(f"Could not read camera {self.config.name}")
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        if frame_rgb.shape[1] != self.config.width or frame_rgb.shape[0] != self.config.height:
            frame_rgb = cv2.resize(frame_rgb, (self.config.width, self.config.height))
        return frame_rgb

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None


class RealSenseCamera(BaseCamera):
    """RealSense backend: binds by serial number, avoids /dev/video* index drift."""

    def __init__(self, config: CameraConfig):
        self.config = config
        self.pipeline = None
        self.serial = str(config.device)
        if not self.serial or self.serial == "0":
            raise ValueError(
                f"RealSense camera '{config.name}' requires a serial number in the "
                f"'device' field (got {config.device!r})."
            )

    def connect(self) -> None:
        try:
            rs = load_realsense()
        except ImportError as exc:
            raise RuntimeError("pyrealsense2 is required for RealSense backend") from exc

        self.pipeline = rs.pipeline()
        cfg = rs.config()
        cfg.enable_device(self.serial)
        cfg.enable_stream(
            rs.stream.color,
            self.config.width,
            self.config.height,
            rs.format.bgr8,
            self.config.fps,
        )
        try:
            self.pipeline.start(cfg)
        except RuntimeError as exc:
            self.pipeline = None
            raise RuntimeError(
                f"Could not start RealSense camera {self.config.name} "
                f"(serial={self.serial}). Is it already in use by another process "
                f"(realsense-viewer, ROS, or another pipeline)? Error: {exc}"
            ) from exc

    def read(self) -> np.ndarray:
        if self.pipeline is None:
            raise RuntimeError(f"RealSense camera {self.config.name} is not connected")
        import cv2
        frames = self.pipeline.wait_for_frames(timeout_ms=5000)
        color_frame = frames.get_color_frame()
        if not color_frame:
            raise RuntimeError(f"RealSense camera {self.config.name} returned no color frame")
        img = np.asanyarray(color_frame.get_data())
        # RealSense bgr8 -> RGB
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if img_rgb.shape[1] != self.config.width or img_rgb.shape[0] != self.config.height:
            img_rgb = cv2.resize(img_rgb, (self.config.width, self.config.height), interpolation=cv2.INTER_AREA)
        return img_rgb

    def close(self) -> None:
        if self.pipeline is not None:
            try:
                self.pipeline.stop()
            except Exception:
                pass
            self.pipeline = None


class CameraManager:
    def __init__(self, configs: dict[str, CameraConfig]):
        self.configs = configs
        self.cameras: dict[str, BaseCamera] = {}

    def connect(self) -> None:
        for name, cfg in self.configs.items():
            camera: BaseCamera
            if cfg.backend == "mock":
                camera = MockCamera(cfg)
            elif cfg.backend == "opencv":
                camera = OpenCVCamera(cfg)
            elif cfg.backend == "realsense":
                camera = RealSenseCamera(cfg)
            else:
                raise ValueError(f"Unsupported camera backend for {name}: {cfg.backend}")
            camera.connect()
            self.cameras[name] = camera

    def read_all(self) -> dict[str, np.ndarray]:
        return {name: camera.read() for name, camera in self.cameras.items()}

    def close(self) -> None:
        for camera in self.cameras.values():
            camera.close()
        self.cameras.clear()


def default_camera_configs(backend: CameraBackend = "mock") -> dict[str, CameraConfig]:
    return {
        "front": CameraConfig(name="front", backend=backend, device=0),
        "left_wrist": CameraConfig(name="left_wrist", backend=backend, device=1),
        "right_wrist": CameraConfig(name="right_wrist", backend=backend, device=2),
    }
