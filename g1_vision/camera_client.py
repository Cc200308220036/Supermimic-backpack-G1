"""ZMQ RGB-D client for the Unitree G1 native head RealSense (served on PC2)."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

import cv2
import numpy as np
import zmq

DEFAULT_CAMERA_HOST = "192.168.123.164"
DEFAULT_METADATA_PORT = 60000
DEFAULT_RGB_PORT = 55555
DEFAULT_DEPTH_PORT = 55565


@dataclass(frozen=True)
class CameraIntrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    model: str = "distortion.inverse_brown_conrady"
    coeffs: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0)


@dataclass(frozen=True)
class CameraMetadata:
    host: str
    rgb_port: int
    depth_port: int
    serial_number: str
    fps: int
    image_shape: tuple[int, int]
    depth_shape: tuple[int, int]
    depth_scale: float
    depth_aligned_to: str
    status: str
    intrinsics: CameraIntrinsics
    raw: dict[str, Any]


@dataclass(frozen=True)
class RgbdFrame:
    bgr: np.ndarray
    depth_u16: np.ndarray
    depth_m: np.ndarray
    metadata: CameraMetadata
    rgb_ts: float
    depth_ts: float


class G1HeadCameraClient:
    """Connects to G1 PC2 TeleImager ZMQ endpoints to grab synchronized RGB + aligned Depth."""

    def __init__(
        self,
        host: str = DEFAULT_CAMERA_HOST,
        metadata_port: int = DEFAULT_METADATA_PORT,
        timeout_ms: int = 5000,
    ) -> None:
        self.host = host
        self.metadata_port = metadata_port
        self.timeout_ms = timeout_ms
        self._ctx: zmq.Context | None = None
        self._sub_rgb: zmq.Socket | None = None
        self._sub_depth: zmq.Socket | None = None
        self._metadata: CameraMetadata | None = None

    def __enter__(self) -> G1HeadCameraClient:
        self.open()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    @property
    def metadata(self) -> CameraMetadata:
        if self._metadata is None:
            raise RuntimeError("Camera client is not open; call open() first.")
        return self._metadata

    def fetch_metadata(self) -> CameraMetadata:
        ctx = self._ctx or zmq.Context.instance()
        req = ctx.socket(zmq.REQ)
        req.linger = 0
        try:
            req.connect(f"tcp://{self.host}:{self.metadata_port}")
            req.send(b"GET_DATA")
            if not req.poll(self.timeout_ms):
                raise TimeoutError(
                    f"Timeout querying camera metadata at tcp://{self.host}:{self.metadata_port}"
                )
            raw = req.recv_json()
        finally:
            req.close()

        head = raw.get("head_camera")
        if not isinstance(head, dict):
            raise RuntimeError("Camera metadata missing 'head_camera' section")
        if head.get("status") != "ready":
            raise RuntimeError(
                f"head_camera not ready: status={head.get('status')}, error={head.get('error')}"
            )
        if not head.get("enable_zmq"):
            raise RuntimeError("head_camera RGB ZMQ stream is disabled")
        if not head.get("enable_depth_zmq"):
            raise RuntimeError("head_camera Depth ZMQ stream is disabled")

        k = head["intrinsics"]
        intrinsics = CameraIntrinsics(
            width=int(k["width"]),
            height=int(k["height"]),
            fx=float(k["fx"]),
            fy=float(k["fy"]),
            cx=float(k["cx"]),
            cy=float(k["cy"]),
            model=str(k.get("model", "")),
            coeffs=tuple(float(v) for v in k.get("coeffs", ())),
        )
        return CameraMetadata(
            host=self.host,
            rgb_port=int(head.get("zmq_port", DEFAULT_RGB_PORT)),
            depth_port=int(head.get("depth_zmq_port", DEFAULT_DEPTH_PORT)),
            serial_number=str(head.get("serial_number", "")),
            fps=int(head.get("fps", 30)),
            image_shape=(int(head["image_shape"][0]), int(head["image_shape"][1])),
            depth_shape=(int(head["depth_shape"][0]), int(head["depth_shape"][1])),
            depth_scale=float(head.get("depth_scale", 0.001)),
            depth_aligned_to=str(head.get("depth_aligned_to", "color")),
            status=str(head.get("status", "")),
            intrinsics=intrinsics,
            raw=raw,
        )

    def open(self, warmup_s: float = 0.15) -> CameraMetadata:
        if self._ctx is None:
            self._ctx = zmq.Context()
        self._metadata = self.fetch_metadata()

        self._sub_rgb = self._ctx.socket(zmq.SUB)
        self._sub_rgb.linger = 0
        self._sub_rgb.setsockopt(zmq.SUBSCRIBE, b"")
        self._sub_rgb.setsockopt(zmq.CONFLATE, 1)
        self._sub_rgb.connect(f"tcp://{self.host}:{self._metadata.rgb_port}")

        self._sub_depth = self._ctx.socket(zmq.SUB)
        self._sub_depth.linger = 0
        self._sub_depth.setsockopt(zmq.SUBSCRIBE, b"")
        self._sub_depth.setsockopt(zmq.CONFLATE, 1)
        self._sub_depth.connect(f"tcp://{self.host}:{self._metadata.depth_port}")

        if warmup_s > 0:
            time.sleep(warmup_s)
        return self._metadata

    def capture(self) -> RgbdFrame:
        if self._sub_rgb is None or self._sub_depth is None or self._metadata is None:
            raise RuntimeError("Camera client is not open; call open() first.")

        if not self._sub_rgb.poll(self.timeout_ms):
            raise TimeoutError(
                f"Timeout waiting for RGB frame on tcp://{self.host}:{self._metadata.rgb_port}"
            )
        rgb_payload = self._sub_rgb.recv()
        rgb_ts = time.time()

        if not self._sub_depth.poll(self.timeout_ms):
            raise TimeoutError(
                f"Timeout waiting for Depth frame on tcp://{self.host}:{self._metadata.depth_port}"
            )
        depth_payload = self._sub_depth.recv()
        depth_ts = time.time()

        if not rgb_payload.startswith(b"\xff\xd8"):
            raise ValueError("Received RGB payload is not a valid JPEG")
        bgr = cv2.imdecode(np.frombuffer(rgb_payload, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("Failed to decode RGB JPEG payload")

        h, w = self._metadata.depth_shape
        expected_bytes = h * w * 2
        if len(depth_payload) != expected_bytes:
            raise ValueError(
                f"Depth payload size mismatch: got {len(depth_payload)} bytes, expected {expected_bytes}"
            )
        depth_u16 = np.frombuffer(depth_payload, dtype="<u2").reshape(h, w).copy()
        depth_m = depth_u16.astype(np.float32) * np.float32(self._metadata.depth_scale)

        return RgbdFrame(
            bgr=bgr,
            depth_u16=depth_u16,
            depth_m=depth_m,
            metadata=self._metadata,
            rgb_ts=rgb_ts,
            depth_ts=depth_ts,
        )

    def close(self) -> None:
        if self._sub_rgb is not None:
            self._sub_rgb.close()
            self._sub_rgb = None
        if self._sub_depth is not None:
            self._sub_depth.close()
            self._sub_depth = None
        if self._ctx is not None:
            self._ctx.term()
            self._ctx = None
