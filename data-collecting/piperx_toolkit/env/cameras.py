from __future__ import annotations

import logging
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

logger = logging.getLogger(__name__)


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
    """RealSense backend: binds by serial number, avoids /dev/video* index drift.

    默认启动后台读帧线程持续消费硬件缓冲并仅保留最新一帧，避免多路 D435 在主控制循环中
    串行阻塞 wait_for_frames() 导致掉频和陈旧帧积压。
    """

    def __init__(self, config: CameraConfig, *, threaded: bool = True):
        self.config = config
        self.threaded = threaded
        self.pipeline = None
        self.serial = str(config.device)
        if not self.serial or self.serial == "0":
            raise ValueError(
                f"RealSense camera '{config.name}' requires a serial number in the "
                f"'device' field (got {config.device!r})."
            )
        self._lock = threading.Lock()
        self._ready = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._latest_frame: np.ndarray | None = None
        self._error: Exception | None = None

    def _capture_once(self, timeout_ms: int = 5000) -> np.ndarray:
        if self.pipeline is None:
            raise RuntimeError(f"RealSense camera {self.config.name} is not connected")
        import cv2

        frames = self.pipeline.wait_for_frames(timeout_ms=timeout_ms)
        color_frame = frames.get_color_frame()
        if not color_frame:
            raise RuntimeError(f"RealSense camera {self.config.name} returned no color frame")
        img = np.asanyarray(color_frame.get_data())
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if img_rgb.shape[1] != self.config.width or img_rgb.shape[0] != self.config.height:
            img_rgb = cv2.resize(img_rgb, (self.config.width, self.config.height), interpolation=cv2.INTER_AREA)
        return img_rgb

    def _reader_loop(self) -> None:
        consecutive_errors = 0
        while not self._stop.is_set():
            try:
                frame = self._capture_once(timeout_ms=1000)
                consecutive_errors = 0
                with self._lock:
                    self._latest_frame = frame
                    self._error = None
                self._ready.set()
            except Exception as exc:
                if self._stop.is_set():
                    break
                consecutive_errors += 1
                if not self._ready.is_set() or consecutive_errors >= 5:
                    with self._lock:
                        self._error = exc
                    self._ready.set()
                    if consecutive_errors >= 5:
                        logger.warning("RealSense camera %s reader failed %d times: %s", self.config.name, consecutive_errors, exc)
                        break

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

        if self.threaded:
            self._stop.clear()
            self._ready.clear()
            with self._lock:
                self._latest_frame = None
                self._error = None
            self._thread = threading.Thread(
                target=self._reader_loop,
                name=f"realsense-{self.config.name}",
                daemon=True,
            )
            self._thread.start()
            if not self._ready.wait(timeout=5.0):
                self.close()
                raise RuntimeError(f"RealSense camera {self.config.name} (serial={self.serial}) timed out waiting for first frame")
            with self._lock:
                if self._error is not None and self._latest_frame is None:
                    err = self._error
                    self.close()
                    raise RuntimeError(f"RealSense camera {self.config.name} failed on startup: {err}") from err

    def read(self) -> np.ndarray:
        if self.pipeline is None:
            raise RuntimeError(f"RealSense camera {self.config.name} is not connected")
        if not self.threaded:
            return self._capture_once(timeout_ms=5000)
        with self._lock:
            if self._error is not None:
                raise RuntimeError(f"RealSense camera {self.config.name} stream error: {self._error}") from self._error
            if self._latest_frame is None:
                raise RuntimeError(f"RealSense camera {self.config.name} has no frame available")
            return self._latest_frame.copy()

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self.pipeline is not None:
            try:
                self.pipeline.stop()
            except Exception:
                pass
            self.pipeline = None
        with self._lock:
            self._latest_frame = None
            self._error = None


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
