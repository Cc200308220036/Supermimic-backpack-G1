"""Read-only PC2 chest_camera metadata adapter for Agent-Harness BridgeSession.

Reads `chest_camera` (ports 55558/55568) from PC2 TeleImager GET_DATA (:60000) and
constructs Agent-Harness's `HeadCameraSource` without modifying any file in ~/src/agent-harness.
"""

from __future__ import annotations

from urllib.parse import urlsplit

from pydantic import ConfigDict, PositiveFloat, TypeAdapter, ValidationError
import zmq

from hpr_bp_g1_bridge.camera import CameraCalibration, HeadCameraSource


DEFAULT_CONFIG_ENDPOINT = "tcp://192.168.123.164:60000"
DEFAULT_CHEST_RGB_STREAM = "tcp://192.168.123.164:55558"
DEFAULT_CHEST_DEPTH_STREAM = "tcp://192.168.123.164:55568"


def read_camera_config(
    endpoint: str = DEFAULT_CONFIG_ENDPOINT,
    *,
    camera_key: str = "chest_camera",
    timeout_ms: int = 1000,
) -> tuple[HeadCameraSource, dict]:
    """Query PC2 TeleImager GET_DATA and parse the requested camera section into HeadCameraSource."""
    address = urlsplit(endpoint)
    if (
        address.scheme != "tcp"
        or address.hostname is None
        or address.hostname == "*"
        or address.port is None
        or not 1 <= address.port <= 65535
    ):
        raise ValueError(f"无效的 TeleImager 配置端点：{endpoint}")

    with zmq.Context() as context, context.socket(zmq.REQ) as request:
        request.setsockopt(zmq.LINGER, 0)
        request.setsockopt(zmq.SNDTIMEO, timeout_ms)
        request.setsockopt(zmq.RCVTIMEO, timeout_ms)
        request.setsockopt(zmq.IPV6, int(":" in address.hostname))
        try:
            request.connect(endpoint)
            request.send(b"GET_DATA")
            payload = request.recv_json()
        except (TypeError, ValueError, zmq.ZMQError) as error:
            raise ValueError(f"读取 PC2 相机配置失败（{endpoint}）：{error}") from error

    if not isinstance(payload, dict):
        raise ValueError("PC2 返回的相机配置不是 JSON 对象")
    cam = payload.get(camera_key)
    if not isinstance(cam, dict):
        raise ValueError(f"PC2 相机配置中缺少 '{camera_key}' 字段，可用：{list(payload.keys())}")
    if cam.get("status") != "ready":
        raise ValueError(f"{camera_key} 未就绪：status={cam.get('status')}, error={cam.get('error')}")

    issues: list[str] = []
    host = f"[{address.hostname}]" if ":" in address.hostname else address.hostname

    def stream_endpoint(enabled_key: str, port_key: str) -> str | None:
        if cam.get(enabled_key) is not True:
            return None
        port = cam.get(port_key)
        if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
            issues.append(f"Invalid or missing {port_key}")
            return None
        return f"tcp://{host}:{port}"

    rgb_endpoint = stream_endpoint("enable_zmq", "zmq_port")
    depth_endpoint = stream_endpoint("enable_depth_zmq", "depth_zmq_port")

    calibration = None
    if cam.get("intrinsics") is not None:
        try:
            calibration = CameraCalibration.model_validate(cam["intrinsics"])
        except ValidationError as error:
            issues.append(f"Invalid intrinsics: {error}")

    depth_scale = None
    if cam.get("depth_scale") is not None:
        try:
            depth_scale = TypeAdapter(
                PositiveFloat, config=ConfigDict(allow_inf_nan=False, strict=True)
            ).validate_python(cam["depth_scale"])
        except ValidationError:
            issues.append("Invalid depth_scale")

    aligned_to = cam.get("depth_aligned_to")
    aligned_to = aligned_to if isinstance(aligned_to, str) else None
    shape = cam.get("depth_shape")
    if shape is None and aligned_to == "color":
        shape = cam.get("image_shape")

    depth_shape = None
    if (
        isinstance(shape, list)
        and len(shape) == 2
        and all(isinstance(x, int) and not isinstance(x, bool) and x > 0 for x in shape)
    ):
        depth_shape = (shape[0], shape[1])
    elif depth_endpoint is not None:
        issues.append("Invalid or missing depth_shape")

    if depth_endpoint is not None and cam.get("depth_dtype", "uint16") != "uint16":
        issues.append("Unsupported depth_dtype; expected uint16")
        depth_endpoint = None

    source = HeadCameraSource(
        rgb_endpoint=rgb_endpoint,
        depth_endpoint=depth_endpoint,
        depth_shape=depth_shape,
        calibration=calibration,
        depth_scale=depth_scale,
        depth_aligned_to=aligned_to,
        issues=tuple(issues),
    )
    return source, cam
