"""CPU-isolated vision bridge connecting g1_vision (PC2 RealSense) to button_deployment.live_planner.

Runs inside the dedicated CPU 6/7 planner worker subprocess so the real-time SCHED_FIFO
control process never forks, never opens a second DDS channel, and never imports pyzmq.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Callable

import numpy as np

VISION_PYTHON_ENV = "G1_VISION_PYTHON"
VISION_PYTHONPATH_ENV = "G1_VISION_PYTHONPATH"
DEFAULT_G1_VISION_PYTHON = "/home/jeir/miniconda3/envs/unitree-lerobot/bin/python"


@dataclass(frozen=True)
class VisionConfig:
    camera_host: str = "192.168.123.164"
    meta_port: int = 60000
    timeout_ms: int = 4000
    frames: int = 5
    min_valid: int = 3
    max_spread_m: float = 0.015
    min_sat: int = 90
    min_val: int = 30
    hue_range: tuple[int, int] | None = None
    depth_min_m: float = 0.20
    depth_max_m: float = 1.20
    optical_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    auto_on_anchor: bool = True
    vision_python: str | None = None
    vision_pythonpath: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> VisionConfig:
        data = dict(raw)
        if data.get("hue_range") is not None:
            data["hue_range"] = (int(data["hue_range"][0]), int(data["hue_range"][1]))
        if data.get("optical_offset_m") is not None:
            off = data["optical_offset_m"]
            data["optical_offset_m"] = (float(off[0]), float(off[1]), float(off[2]))
        return cls(**data)


def resolve_vision_root(explicit: str | None = None) -> Path | None:
    """Locate directory containing the `g1_vision` package."""
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    env_path = os.environ.get(VISION_PYTHONPATH_ENV)
    if env_path:
        for part in env_path.split(os.pathsep):
            if part:
                candidates.append(Path(part))
    here = Path(__file__).resolve()
    # Local workspace: <ws>/G1_work/button_deployment/vision_bridge.py -> <ws>/g1_vision
    # G1 deployment:   <ws>/button-deployment-20261207/G1_work/button_deployment/... -> <ws>/g1_vision
    for parent in here.parents:
        candidates.append(parent)
    for root in candidates:
        if (root / "g1_vision" / "kinematics.py").is_file():
            return root
    return None


def resolve_vision_python(explicit: str | None = None) -> str:
    """Choose a Python executable that has pyzmq + cv2 + numpy."""
    for candidate in (explicit, os.environ.get(VISION_PYTHON_ENV)):
        if candidate and Path(candidate).is_file():
            return str(candidate)
    # Prefer current interpreter if pyzmq is already available here
    try:
        import zmq  # noqa: F401
        import cv2  # noqa: F401
        return sys.executable
    except ImportError:
        pass
    if Path(DEFAULT_G1_VISION_PYTHON).is_file():
        return DEFAULT_G1_VISION_PYTHON
    return sys.executable


def _ensure_g1_vision_on_syspath(vision_pythonpath: str | None = None) -> Path:
    root = resolve_vision_root(vision_pythonpath)
    if root is None:
        raise RuntimeError(
            "找不到 g1_vision 模块目录，请确认 g1_vision 已同步或设置 G1_VISION_PYTHONPATH"
        )
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    return root


def _subprocess_env(vision_root: Path) -> dict[str, str]:
    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    prev = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{vision_root}{os.pathsep}{prev}" if prev else str(vision_root)
    return env


def _run_capture_subprocess(
    config: VisionConfig,
    args: list[str],
    *,
    timeout_s: float,
) -> dict[str, Any]:
    vision_root = _ensure_g1_vision_on_syspath(config.vision_pythonpath)
    py = resolve_vision_python(config.vision_python)
    cmd = [py, "-m", "g1_vision.capture_optical", *args]
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(vision_root),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env=_subprocess_env(vision_root),
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"视觉采集进程超时（>{timeout_s:g} 秒）") from exc
    except OSError as exc:
        raise RuntimeError(f"无法启动视觉采集进程（{py}）：{exc}") from exc

    stdout = proc.stdout.strip()
    if not stdout:
        err_tail = proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else "无输出"
        raise RuntimeError(f"视觉采集无返回（退出码 {proc.returncode}）：{err_tail}")
    try:
        return json.loads(stdout.splitlines()[-1])
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"视觉采集输出 JSON 解析失败：{stdout[:200]}") from exc


def probe_vision(config: VisionConfig, *, timeout_s: float = 6.0) -> dict[str, Any]:
    """Probe PC2 RealSense ZMQ metadata readiness without touching DDS."""
    py = resolve_vision_python(config.vision_python)
    if py == sys.executable:
        _ensure_g1_vision_on_syspath(config.vision_pythonpath)
        from g1_vision.capture_optical import probe_camera

        return probe_camera(
            camera_host=config.camera_host,
            meta_port=config.meta_port,
            timeout_ms=config.timeout_ms,
        )
    return _run_capture_subprocess(
        config,
        [
            "--probe-only",
            "--camera-host",
            config.camera_host,
            "--meta-port",
            str(config.meta_port),
            "--timeout-ms",
            str(config.timeout_ms),
        ],
        timeout_s=timeout_s,
    )


def _capture_optical(
    config: VisionConfig,
    save_dir: Path | None = None,
    tag: str | None = None,
) -> dict[str, Any]:
    py = resolve_vision_python(config.vision_python)
    if py == sys.executable:
        _ensure_g1_vision_on_syspath(config.vision_pythonpath)
        from g1_vision.button_detector import ButtonDetectorConfig
        from g1_vision.capture_optical import capture_and_detect_optical

        det_cfg = ButtonDetectorConfig(
            min_saturation=config.min_sat,
            min_value=config.min_val,
            hue_range=config.hue_range,
            depth_min_m=config.depth_min_m,
            depth_max_m=config.depth_max_m,
        )
        return capture_and_detect_optical(
            camera_host=config.camera_host,
            meta_port=config.meta_port,
            timeout_ms=config.timeout_ms,
            num_frames=config.frames,
            min_valid=config.min_valid,
            max_spread_m=config.max_spread_m,
            detector_cfg=det_cfg,
            save_dir=save_dir,
            tag=tag,
        )

    cli = [
        "--camera-host",
        config.camera_host,
        "--meta-port",
        str(config.meta_port),
        "--timeout-ms",
        str(config.timeout_ms),
        "--frames",
        str(config.frames),
        "--min-valid",
        str(config.min_valid),
        "--max-spread-m",
        str(config.max_spread_m),
        "--min-sat",
        str(config.min_sat),
        "--min-val",
        str(config.min_val),
        "--depth-min",
        str(config.depth_min_m),
        "--depth-max",
        str(config.depth_max_m),
    ]
    if config.hue_range is not None:
        cli.extend(["--hue", str(config.hue_range[0]), str(config.hue_range[1])])
    if save_dir is not None:
        cli.extend(["--save-dir", str(save_dir)])
    if tag is not None:
        cli.extend(["--tag", tag])
    timeout_s = max(6.0, config.timeout_ms / 1000.0 + config.frames * 0.5 + 3.0)
    return _run_capture_subprocess(config, cli, timeout_s=timeout_s)


def _write_anchor_overlay(
    saved: dict[str, str],
    result: dict[str, Any],
    save_dir: Path,
    tag: str,
) -> dict[str, str]:
    """Stamp the final horizontal anchor-pelvis XYZ onto the optical annotated image if available."""
    out_saved = dict(saved)
    json_path = save_dir / f"{tag}_vision.json"
    json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    out_saved["vision_json_path"] = str(json_path)

    opt_img_path = saved.get("optical_annotated_path")
    if not opt_img_path or not Path(opt_img_path).is_file():
        return out_saved
    try:
        import cv2

        img = cv2.imread(opt_img_path)
        if img is None:
            return out_saved
        h = img.shape[0]
        ax, ay, az = result["anchor_horiz_xyz"]
        cv2.rectangle(img, (10, h - 32), (485, h - 10), (15, 23, 42), -1)
        cv2.putText(
            img,
            f"Anchor(h): X={ax:+.4f}, Y={ay:+.4f}, Z={az:+.4f} m",
            (20, h - 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (134, 239, 172),
            1,
            cv2.LINE_AA,
        )
        anchor_img = save_dir / f"{tag}_anchor.jpg"
        cv2.imwrite(str(anchor_img), img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        out_saved["anchor_annotated_path"] = str(anchor_img)
    except Exception:
        pass
    return out_saved


def detect_in_anchor_frame(
    anchor_q: np.ndarray,
    anchor_base: np.ndarray,
    config: VisionConfig,
    *,
    save_dir: Path | None = None,
    tag: str | None = None,
    optical_capture_fn: Callable[[VisionConfig, Path | None, str | None], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Capture button in camera optical frame and convert into R1+Y horizontal anchor pelvis frame."""
    _ensure_g1_vision_on_syspath(config.vision_pythonpath)
    from g1_vision.kinematics import (
        rotate_normal_to_anchor_horiz,
        transform_camera_point_to_anchor_horiz,
    )

    raw = (
        optical_capture_fn(config, save_dir, tag)
        if optical_capture_fn is not None
        else _capture_optical(config, save_dir=save_dir, tag=tag)
    )
    if not isinstance(raw, dict) or not raw.get("ok"):
        reason = raw.get("error", "视觉检测失败") if isinstance(raw, dict) else "视觉返回格式异常"
        raise ValueError(str(reason))

    p_opt = raw["camera_optical_xyz"]
    tf = transform_camera_point_to_anchor_horiz(
        p_opt,
        anchor_q,
        anchor_base,
        optical_offset_in_d435=config.optical_offset_m,
    )

    board_normal_horiz = None
    board_tilt_deg = None
    if raw.get("board_normal_opt") is not None:
        n_h, tilt_deg = rotate_normal_to_anchor_horiz(raw["board_normal_opt"], anchor_q, anchor_base)
        board_normal_horiz = [round(v, 4) for v in n_h]
        board_tilt_deg = round(tilt_deg, 2)

    result: dict[str, Any] = {
        "timestamp": raw.get("timestamp"),
        "elapsed_ms": raw.get("elapsed_ms"),
        "camera": raw.get("camera"),
        "pixel": raw.get("pixel"),
        "shape": raw.get("shape"),
        "depth": raw.get("depth"),
        "multiframe": raw.get("multiframe"),
        "camera_optical_xyz": [round(v, 5) for v in tf.camera_optical_xyz],
        "d435_link_xyz": [round(v, 5) for v in tf.d435_link_xyz],
        "torso_link_xyz": [round(v, 5) for v in tf.torso_link_xyz],
        "pelvis_body_xyz": [round(v, 5) for v in tf.pelvis_body_xyz],
        "anchor_horiz_xyz": [round(v, 5) for v in tf.anchor_horiz_xyz],
        "optical_offset_m": list(config.optical_offset_m),
        "waist_deg": [round(v, 2) for v in tf.waist_deg],
        "anchor_yaw_deg": round(tf.anchor_yaw_deg, 2),
        "pelvis_roll_deg": round(tf.pelvis_roll_deg, 2),
        "pelvis_pitch_deg": round(tf.pelvis_pitch_deg, 2),
        "board_normal_horiz": board_normal_horiz,
        "board_tilt_from_vertical_deg": board_tilt_deg,
        "saved": raw.get("saved") or {},
    }
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        resolved_tag = tag or f"vision_{int(raw.get('timestamp') or 0)}"
        result["saved"] = _write_anchor_overlay(result["saved"], result, save_dir, resolved_tag)
    return result
