#!/usr/bin/env python3
"""Read-only high-button vision localization using G1 chest_camera (:55558/:55568) + Agent-Harness SAM 3.

Strictly READ-ONLY:
  - Imports SAM 3, BridgeSession, CameraReceiver, localize_point, and G1-BP URDF read-only from ~/src/agent-harness.
  - Subscribes read-only to PC2 chest_camera RGB-D and G1 rt/lowstate (zero motor commands).
  - Supports single-shot JSON mode (--once) and zero-lag live Web UI mode (--web-port 8099)
    with live query switching, multi-frame stability stats, snapshot saving, and read-only
    fingertip touch accuracy verification.
"""

from __future__ import annotations

import argparse
from collections import deque
from contextlib import ExitStack
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import socket
import sys
from threading import Event, Lock, Thread
from time import monotonic, perf_counter, sleep
from typing import Any

PACKAGE = Path(__file__).resolve().parent
HARNESS = Path(os.environ.get("HARNESS_BUTTON_AGENT_ROOT", Path.home() / "src" / "agent-harness")).resolve()
DEFAULT_EXTRINSICS = PACKAGE / "chest_extrinsics.json"
DEFAULT_CONFIG_ENDPOINT = "tcp://192.168.123.164:60000"
DEFAULT_QUERY = "blue button"
MAX_RGB_DEPTH_GAP_S = 0.15
ROBOT_STATE_INTERFACE = "enP2p1s0"


def add_agent_modules() -> None:
    for module in ("hpr-bp-g1", "hpr-bp-g1-bridge"):
        directory = str(HARNESS / "modules" / module / "src")
        if directory not in sys.path:
            sys.path.insert(0, directory)


class ChestDepthSink:
    def __init__(self, session: Any) -> None:
        self.session = session

    def observe(self, payload: bytes, *, camera: str) -> None:
        self.session.observe_depth(payload)


def next_chest_frame(session: Any, previous_rgb_time: str | None, *, timeout_s: float = 5.0) -> Any:
    deadline = monotonic() + timeout_s
    while monotonic() < deadline:
        snapshot = session.head_frame()
        if snapshot.rgb_jpeg is not None and snapshot.rgb_received_at != previous_rgb_time:
            return snapshot
        sleep(0.01)
    raise TimeoutError(f"{timeout_s:g} 秒内未收到新的胸口相机画面")


def load_segmenter() -> Any:
    add_agent_modules()
    import torch
    from hpr_bp_g1.perception.sam3 import Sam3Segmenter

    device = "cuda" if torch.cuda.is_available() else "cpu"
    segmenter = Sam3Segmenter(HARNESS / "data/models/sam3", device=device)
    print(f"正在加载 Agent-Harness SAM 3（{device}）...", file=sys.stderr, flush=True)
    segmenter.load()
    print("SAM 3 加载完成。", file=sys.stderr, flush=True)
    return segmenter


def locate_candidates(snapshot: Any, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    import cv2
    from hpr_bp_g1.prototype.backends.camera import localize_point
    from hpr_bp_g1.prototype.backends.perception import Detection, Frame
    from hpr_bp_g1.prototype.common import ToolFailure

    if not candidates:
        return []

    issues = list(snapshot.rgbd_errors)
    if snapshot.rgb_received_at is None or snapshot.depth_received_at is None:
        issues.append("缺少彩色图或深度接收时间")
    else:
        rgb_time = datetime.fromisoformat(snapshot.rgb_received_at)
        depth_time = datetime.fromisoformat(snapshot.depth_received_at)
        gap_s = abs((rgb_time - depth_time).total_seconds())
        if gap_s > MAX_RGB_DEPTH_GAP_S:
            issues.append(f"彩色图与深度接收时间相差 {gap_s * 1000:.1f} ms")

    frame = None
    if not issues:
        frame = Frame(
            image=snapshot.rgb_jpeg,
            depth=snapshot.depth_raw.tobytes(),
            depth_scale_m=snapshot.depth_scale,
            calibration=snapshot.calibration.model_dump(),
        )

    detections = []
    for candidate in candidates:
        x0, y0, x1, y1 = candidate["box"]
        result: dict[str, Any] = {
            "box_xyxy": [int(x0), int(y0), int(x1), int(y1)],
            "score": round(float(candidate["score"]), 4),
            "localization": None,
        }
        if frame is None:
            result["localization_error"] = "，".join(issues)
        else:
            encoded, mask = cv2.imencode(".png", candidate["mask"].astype("uint8") * 255)
            if not encoded:
                result["localization_error"] = "按键分割掩码编码失败"
            else:
                target = Detection(box_xyxy=(x0, y0, x1 + 1, y1 + 1), mask_png=mask.tobytes())
                try:
                    geometry = localize_point(snapshot.frame_id, frame, target, pixel=None)
                    result["localization"] = geometry.model_dump(mode="json")
                except ToolFailure as error:
                    result["localization_error"] = error.error.message
        detections.append(result)
    return detections


def draw_detections(bgr: Any, candidates: list[dict[str, Any]], detections: list[dict[str, Any]], query: str, inference_ms: float) -> Any:
    import cv2
    import numpy as np

    vis = bgr.copy()
    h, w = vis.shape[:2]

    # Subtle crosshair at optical center
    cv2.line(vis, (w // 2 - 12, h // 2), (w // 2 + 12, h // 2), (100, 100, 100), 1)
    cv2.line(vis, (w // 2, h // 2 - 12), (w // 2, h // 2 + 12), (100, 100, 100), 1)

    palette = [(40, 220, 60), (255, 190, 0), (80, 140, 255), (220, 80, 220)]
    for idx, (cand, det) in enumerate(zip(candidates, detections)):
        color = palette[idx % len(palette)]
        mask = cand.get("mask")
        if mask is not None and mask.shape == (h, w):
            overlay = vis.copy()
            overlay[mask > 0] = color
            vis = cv2.addWeighted(overlay, 0.30, vis, 0.70, 0)

        x0, y0, x1, y1 = det["box_xyxy"]
        cv2.rectangle(vis, (x0, y0), (x1, y1), color, 2)

        loc = det.get("localization")
        pelvis = det.get("pelvis_localization")
        if loc is not None and loc.get("selected_pixel"):
            su = int(loc["selected_pixel"]["u"])
            sv = int(loc["selected_pixel"]["v"])
            cv2.drawMarker(vis, (su, sv), (0, 60, 255), cv2.MARKER_CROSS, 14, 2)

        label = f"#{idx + 1} {det['score']:.2f}"
        if pelvis is not None:
            hx, hy, hz = pelvis["pelvis_horiz_m"]
            label += f" | H({hx:+.3f},{hy:+.3f},{hz:+.3f})m"
        elif loc is not None:
            ox, oy, oz = loc["position_m"]
            label += f" | OPT({ox:+.3f},{oy:+.3f},{oz:.3f})m"
        cv2.putText(vis, label, (max(4, x0), max(46, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 2, cv2.LINE_AA)

    n_valid = sum(1 for d in detections if d.get("pelvis_localization") is not None)
    banner_color = (25, 115, 35) if n_valid == 1 else ((15, 95, 165) if n_valid > 1 else (30, 35, 65))
    banner = f"CHEST SAM3 | query='{query}' | found={len(detections)} (3D={n_valid}) | {inference_ms:.0f}ms"
    cv2.rectangle(vis, (0, 0), (w, 30), banner_color, -1)
    cv2.putText(vis, banner[:84], (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    return vis


def run_once(
    *,
    config_endpoint: str,
    extrinsics_path: Path,
    query: str,
    interface: str,
    offset_m: tuple[float, float, float],
    save_dir: Path | None,
) -> dict[str, Any]:
    import cv2
    import numpy as np

    add_agent_modules()
    from hpr_bp_g1.runtime.arm_sdk import lowstate_subscription
    from hpr_bp_g1_bridge.receiver import CameraReceiver
    from hpr_bp_g1_bridge.session import BridgeSession
    from chest_camera import read_camera_config
    from chest_pelvis import ChestPelvisTracker

    source, cam_meta = read_camera_config(config_endpoint, camera_key="chest_camera")
    session = BridgeSession()
    session.configure_head(source)

    with ExitStack() as cleanup:
        cleanup.callback(session.close)
        rgb_rx = CameraReceiver(session, image_endpoint=source.rgb_endpoint)
        cleanup.callback(rgb_rx.close)
        rgb_rx.start()
        if source.depth_endpoint is not None and source.depth_shape is not None:
            depth_rx = CameraReceiver(ChestDepthSink(session), image_endpoint=source.depth_endpoint, stream="depth")
            cleanup.callback(depth_rx.close)
            depth_rx.start()

        tracker = None
        pelvis_error = None
        try:
            tracker = ChestPelvisTracker(extrinsics_path, horiz_offset_m=offset_m)
            cleanup.enter_context(lowstate_subscription(interface, tracker.update))
        except Exception as error:
            tracker = None
            pelvis_error = f"读取腰部状态失败：{error}"
            print(pelvis_error, file=sys.stderr, flush=True)

        prev_time = next_chest_frame(session, None).rgb_received_at
        segmenter = load_segmenter()

        best_result = None
        best_bgr = None
        best_vis = None
        best_jpeg = None
        for _ in range(3):
            snapshot = next_chest_frame(session, prev_time)
            prev_time = snapshot.rgb_received_at
            pose = None
            if tracker is not None:
                try:
                    pose = tracker.pose_at(prev_time)
                    pelvis_error = None
                except Exception as error:
                    pelvis_error = str(error)

            bgr = cv2.imdecode(np.frombuffer(snapshot.rgb_jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            started = perf_counter()
            candidates = segmenter.segment(rgb, query)
            inference_ms = round((perf_counter() - started) * 1000.0, 1)
            detections = locate_candidates(snapshot, candidates)
            for det in detections:
                opt = det["localization"]
                det["pelvis_localization"] = None
                if opt is not None and pose is not None:
                    det["pelvis_localization"] = pose.locate(opt["position_m"])
                elif opt is not None:
                    det["pelvis_localization_error"] = pelvis_error

            result = {
                "camera": "chest_camera",
                "camera_serial": cam_meta.get("serial_number"),
                "extrinsics_path": str(extrinsics_path),
                "image_size": [bgr.shape[1], bgr.shape[0]],
                "query": query,
                "frame_id": snapshot.frame_id,
                "rgb_received_at": snapshot.rgb_received_at,
                "depth_received_at": snapshot.depth_received_at,
                "robot_state": None if pose is None else {
                    "received_at": pose.state_received_at,
                    "state_tick": pose.state_tick,
                    "waist_rad": pose.waist_rad,
                    "pelvis_tilt_deg": round(pose.pelvis_tilt_deg, 2),
                    "fingertip_in_horiz_m": [round(v, 5) for v in pose.fingertip_in_horiz_m],
                },
                "inference_ms": inference_ms,
                "detections": detections,
            }
            best_result = result
            best_bgr = bgr
            best_jpeg = snapshot.rgb_jpeg
            best_vis = draw_detections(bgr, candidates, detections, query, inference_ms)
            located = sum(1 for d in detections if d.get("pelvis_localization") is not None)
            if located == 1:
                break

        if best_result is None:
            raise RuntimeError("未能解码有效胸口相机帧")

        if save_dir is not None:
            save_dir.mkdir(parents=True, exist_ok=True)
            (save_dir / "frame.jpg").write_bytes(best_jpeg)
            cv2.imwrite(str(save_dir / "annotated.jpg"), best_vis)
            (save_dir / "result.json").write_text(json.dumps(best_result, indent=2, ensure_ascii=False) + "\n")
            best_result["saved_dir"] = str(save_dir)
        return best_result


WEB_HTML = """<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>G1 胸口相机高位按键只读视觉定位 (SAM 3)</title>
<style>
  body { background:#0f172a; color:#f1f5f9; font-family:system-ui,sans-serif; margin:14px; }
  .wrap { display:flex; gap:16px; flex-wrap:wrap; justify-content:center; align-items:flex-start; }
  .left { text-align:center; }
  img { border:2px solid #475569; border-radius:8px; max-width:96vw; height:auto; background:#000; }
  .panel { width:450px; max-width:96vw; background:#1e293b; border-radius:8px; padding:14px; font-size:13px; }
  .row { display:flex; gap:8px; align-items:center; flex-wrap:wrap; margin-bottom:10px; }
  input[type=text] { flex:1; min-width:160px; padding:7px 9px; border-radius:6px; border:1px solid #64748b; background:#0f172a; color:#fff; font-size:14px; }
  button { padding:8px 14px; border:none; border-radius:6px; cursor:pointer; font-weight:600; color:#fff; font-size:13px; }
  .b-blue { background:#2563eb; }
  .b-green { background:#16a34a; }
  .b-amber { background:#d97706; }
  .b-purple { background:#9333ea; }
  .chip { background:#334155; padding:4px 9px; font-size:12px; }
  pre { background:#0f172a; padding:10px; border-radius:6px; font-size:12px; color:#bae6fd; white-space:pre-wrap; margin:8px 0; max-height:360px; overflow:auto; }
  #msg { padding:7px 10px; background:#0f172a; border-radius:6px; font-family:monospace; color:#86efac; margin-bottom:8px; min-height:18px; }
</style>
</head>
<body>
<div class="wrap">
  <div class="left">
    <h3 style="margin:0 0 8px 0;">G1 胸口相机高位按键只读定位实测（Agent-Harness SAM 3）</h3>
    <img id="view" width="640" height="480" />
    <div id="fps" style="font-size:12px;color:#94a3b8;margin-top:4px;">连接中...</div>
  </div>
  <div class="panel">
    <div id="msg">只读模式（不发任何电机指令）：将高位按键放入胸口相机视野查看实时 3D 骨盆坐标</div>
    <div class="row">
      <input id="q" type="text" placeholder="SAM 3 提示词，如 blue button" />
      <button class="b-blue" onclick="setQuery()">切换提示词</button>
    </div>
    <div class="row">
      <button class="chip" onclick="quickQ('blue button')">blue button</button>
      <button class="chip" onclick="quickQ('round push button')">round push button</button>
      <button class="chip" onclick="quickQ('red button')">red button</button>
      <button class="chip" onclick="quickQ('elevator button')">elevator button</button>
    </div>
    <div class="row">
      <button class="b-green" onclick="post('/snapshot')">保存实测快照</button>
      <button class="b-amber" onclick="post('/lock_visual')">锁定视觉点(核验用)</button>
      <button class="b-purple" onclick="post('/compare_touch')">与右手中指尖比对误差</button>
    </div>
    <pre id="info">等待 SAM 3 首帧推理...</pre>
    <pre id="cmp" style="display:none;color:#fde68a;"></pre>
  </div>
</div>
<script>
const img = document.getElementById('view');
const fpsEl = document.getElementById('fps');
const msgEl = document.getElementById('msg');
let frames = 0, lastT = performance.now(), busy = false, initQ = false;

async function pullFrame() {
  if (busy) return;
  busy = true;
  try {
    const r = await fetch('/frame.jpg?t=' + Date.now(), {cache:'no-store'});
    if (r.ok) {
      const b = await r.blob();
      const u = URL.createObjectURL(b);
      const old = img.src;
      img.onload = () => {
        if (old && old.startsWith('blob:')) URL.revokeObjectURL(old);
        frames++; const now = performance.now();
        if (now - lastT >= 1000) {
          fpsEl.textContent = 'SAM 3 实时定位 ' + (frames * 1000 / (now - lastT)).toFixed(1) + ' fps';
          frames = 0; lastT = now;
        }
        busy = false; setTimeout(pullFrame, 25);
      };
      img.onerror = () => { busy = false; setTimeout(pullFrame, 250); };
      img.src = u; return;
    }
  } catch (e) {}
  busy = false; setTimeout(pullFrame, 250);
}
pullFrame();

async function pollState() {
  try {
    const s = await (await fetch('/state', {cache:'no-store'})).json();
    if (!initQ && s.query) { document.getElementById('q').value = s.query; initQ = true; }
    let t = `query: "${s.query}" | 耗时: ${s.inference_ms ?? '-'} ms | 检出: ${s.detections.length}\n`;
    if (s.robot_state) {
      const w = s.robot_state.waist_deg || {};
      t += `腰部(deg): yaw=${w.waist_yaw_joint ?? '-'} roll=${w.waist_roll_joint ?? '-'} pitch=${w.waist_pitch_joint ?? '-'} | 骨盆倾角=${s.robot_state.pelvis_tilt_deg}°\n`;
      if (s.robot_state.fingertip_in_horiz_m) {
        const f = s.robot_state.fingertip_in_horiz_m;
        t += `当前右手中指尖(水平骨盆系): X=${f[0].toFixed(4)} Y=${f[1].toFixed(4)} Z=${f[2].toFixed(4)} m\n`;
      }
    }
    if (s.stability) {
      t += `近 ${s.stability.n} 帧抖动 std(mm): X=${s.stability.std_mm[0]} Y=${s.stability.std_mm[1]} Z=${s.stability.std_mm[2]} (总=${s.stability.norm_mm} mm)\n`;
    }
    t += `\n--- 检出目标 (水平骨盆系: +X前, +Y左, +Z上) ---\n`;
    for (let i = 0; i < s.detections.length; i++) {
      const d = s.detections[i];
      t += `#${i+1} score=${d.score} box=[${d.box_xyxy.join(',')}]\n`;
      if (d.pelvis_localization) {
        const p = d.pelvis_localization;
        const h = p.pelvis_horiz_m, b = p.position_m;
        t += `  水平骨盆 XYZ = [${h[0].toFixed(4)}, ${h[1].toFixed(4)}, ${h[2].toFixed(4)}] m\n`;
        t += `  骨盆体系 XYZ = [${b[0].toFixed(4)}, ${b[1].toFixed(4)}, ${b[2].toFixed(4)}] m\n`;
      } else if (d.pelvis_localization_error) {
        t += `  骨盆转换失败: ${d.pelvis_localization_error}\n`;
      }
      if (d.localization) {
        const l = d.localization;
        t += `  相机光学 XYZ = [${l.position_m.map(x=>x.toFixed(4)).join(', ')}] m (深度有效点=${l.valid_sample_count}, std=${(l.depth_std_m*1000).toFixed(1)}mm)\n`;
      } else if (d.localization_error) {
        t += `  深度定位失败: ${d.localization_error}\n`;
      }
    }
    document.getElementById('info').textContent = t;
    const cmp = document.getElementById('cmp');
    if (s.touch_verify) {
      cmp.style.display = 'block';
      cmp.textContent = s.touch_verify;
    }
  } catch (e) {}
  setTimeout(pollState, 350);
}
pollState();

async function post(url, body={}) {
  const r = await fetch(url, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)});
  const d = await r.json();
  msgEl.textContent = d.message || (d.ok ? 'OK' : '失败');
  msgEl.style.color = d.ok ? '#86efac' : '#fca5a5';
}
function setQuery() { post('/query', {query: document.getElementById('q').value.trim()}); }
function quickQ(q) { document.getElementById('q').value = q; setQuery(); }
</script>
</body>
</html>
"""


def local_ip_hint() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("192.168.123.164", 60000))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return "192.168.123.88"


def run_live_web(
    *,
    config_endpoint: str,
    extrinsics_path: Path,
    query: str,
    interface: str,
    offset_m: tuple[float, float, float],
    web_port: int,
    runs_dir: Path,
) -> int:
    import cv2
    import numpy as np

    add_agent_modules()
    from hpr_bp_g1.runtime.arm_sdk import lowstate_subscription
    from hpr_bp_g1_bridge.receiver import CameraReceiver
    from hpr_bp_g1_bridge.session import BridgeSession
    from chest_camera import read_camera_config
    from chest_pelvis import ChestPelvisTracker

    source, cam_meta = read_camera_config(config_endpoint, camera_key="chest_camera")
    session = BridgeSession()
    session.configure_head(source)

    stop_event = Event()
    lock = Lock()
    state: dict[str, Any] = {
        "query": query,
        "inference_ms": None,
        "detections": [],
        "robot_state": None,
        "stability": None,
        "touch_verify": None,
    }
    latest: dict[str, Any] = {"vis_jpeg": None, "raw_jpeg": None, "vis_bgr": None, "result": None}
    locked_visual: dict[str, Any] = {"horiz_m": None, "pelvis_m": None, "query": None}
    history_horiz: deque[np.ndarray] = deque(maxlen=10)

    with ExitStack() as cleanup:
        cleanup.callback(session.close)
        rgb_rx = CameraReceiver(session, image_endpoint=source.rgb_endpoint)
        cleanup.callback(rgb_rx.close)
        rgb_rx.start()
        if source.depth_endpoint is not None and source.depth_shape is not None:
            depth_rx = CameraReceiver(ChestDepthSink(session), image_endpoint=source.depth_endpoint, stream="depth")
            cleanup.callback(depth_rx.close)
            depth_rx.start()

        tracker = None
        pelvis_err = None
        try:
            tracker = ChestPelvisTracker(extrinsics_path, horiz_offset_m=offset_m)
            cleanup.enter_context(lowstate_subscription(interface, tracker.update))
        except Exception as error:
            pelvis_err = f"读取腰部状态失败：{error}"
            print(pelvis_err, file=sys.stderr, flush=True)

        prev_time = next_chest_frame(session, None).rgb_received_at
        segmenter = load_segmenter()

        def infer_loop() -> None:
            nonlocal prev_time, pelvis_err
            while not stop_event.is_set():
                try:
                    snapshot = next_chest_frame(session, prev_time, timeout_s=2.0)
                    prev_time = snapshot.rgb_received_at
                    with lock:
                        cur_query = state["query"]
                    pose = None
                    if tracker is not None:
                        try:
                            pose = tracker.pose_at(prev_time)
                            pelvis_err = None
                        except Exception as err:
                            pelvis_err = str(err)

                    bgr = cv2.imdecode(np.frombuffer(snapshot.rgb_jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
                    if bgr is None:
                        continue
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    t0 = perf_counter()
                    candidates = segmenter.segment(rgb, cur_query)
                    ms = round((perf_counter() - t0) * 1000.0, 1)
                    detections = locate_candidates(snapshot, candidates)
                    for det in detections:
                        opt = det["localization"]
                        det["pelvis_localization"] = None
                        if opt is not None and pose is not None:
                            det["pelvis_localization"] = pose.locate(opt["position_m"])
                        elif opt is not None:
                            det["pelvis_localization_error"] = pelvis_err

                    valid_dets = [d for d in detections if d.get("pelvis_localization") is not None]
                    stability = None
                    if len(valid_dets) == 1:
                        history_horiz.append(np.asarray(valid_dets[0]["pelvis_localization"]["pelvis_horiz_m"], dtype=float))
                        if len(history_horiz) >= 3:
                            arr = np.vstack(history_horiz)
                            std_mm = np.std(arr, axis=0) * 1000.0
                            stability = {
                                "n": len(history_horiz),
                                "std_mm": [round(float(v), 2) for v in std_mm],
                                "norm_mm": round(float(np.linalg.norm(std_mm)), 2),
                            }

                    vis = draw_detections(bgr, candidates, detections, cur_query, ms)
                    ok_enc, enc = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                    robot_st = None if pose is None else {
                        "received_at": pose.state_received_at,
                        "state_tick": pose.state_tick,
                        "waist_deg": {k: round(float(np.degrees(v)), 2) for k, v in pose.waist_rad.items()},
                        "pelvis_tilt_deg": round(pose.pelvis_tilt_deg, 2),
                        "fingertip_in_horiz_m": [round(v, 5) for v in pose.fingertip_in_horiz_m],
                    }
                    full_res = {
                        "camera": "chest_camera",
                        "camera_serial": cam_meta.get("serial_number"),
                        "extrinsics_path": str(extrinsics_path),
                        "query": cur_query,
                        "frame_id": snapshot.frame_id,
                        "rgb_received_at": snapshot.rgb_received_at,
                        "depth_received_at": snapshot.depth_received_at,
                        "robot_state": robot_st,
                        "inference_ms": ms,
                        "detections": detections,
                    }
                    with lock:
                        state["inference_ms"] = ms
                        state["detections"] = detections
                        state["robot_state"] = robot_st
                        state["stability"] = stability
                        latest["raw_jpeg"] = snapshot.rgb_jpeg
                        latest["vis_bgr"] = vis
                        latest["result"] = full_res
                        if ok_enc:
                            latest["vis_jpeg"] = enc.tobytes()
                except Exception as exc:
                    print(f"[推理循环警告] {exc}", file=sys.stderr, flush=True)
                    sleep(0.2)

        worker = Thread(target=infer_loop, name="chest-sam3-live", daemon=True)
        worker.start()

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def setup(self) -> None:
                super().setup()
                try:
                    self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                except OSError:
                    pass

            def log_message(self, _fmt: str, *_args: Any) -> None:
                pass

            def _json(self, obj: dict[str, Any]) -> None:
                b = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(b)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(b)

            def do_GET(self) -> None:
                path = self.path.split("?", 1)[0]
                if path in ("/", "/index.html"):
                    b = WEB_HTML.encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(b)))
                    self.end_headers()
                    self.wfile.write(b)
                    return
                if path == "/frame.jpg":
                    with lock:
                        jpg = latest["vis_jpeg"]
                    if jpg is None:
                        self.send_response(503); self.send_header("Content-Length", "0"); self.end_headers(); return
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(jpg)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(jpg)
                    return
                if path == "/state":
                    with lock:
                        snap = dict(state)
                    self._json(snap)
                    return
                self.send_error(404)

            def do_POST(self) -> None:
                path = self.path.split("?", 1)[0]
                n = int(self.headers.get("Content-Length", "0"))
                data = json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}
                if path == "/query":
                    new_q = str(data.get("query", "")).strip()
                    if not new_q:
                        self._json({"ok": False, "message": "提示词不能为空"}); return
                    with lock:
                        state["query"] = new_q
                        history_horiz.clear()
                    self._json({"ok": True, "message": f"已切换 SAM 3 提示词为：'{new_q}'"})
                elif path == "/snapshot":
                    with lock:
                        raw_j, vis_b, res = latest["raw_jpeg"], latest["vis_bgr"], latest["result"]
                    if raw_j is None or res is None:
                        self._json({"ok": False, "message": "尚无有效帧可保存"}); return
                    out = runs_dir / f"snap-{datetime.now().strftime('%Y%m%dT%H%M%S')}"
                    out.mkdir(parents=True, exist_ok=True)
                    (out / "frame.jpg").write_bytes(raw_j)
                    cv2.imwrite(str(out / "annotated.jpg"), vis_b)
                    (out / "observation.json").write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n")
                    print(f"已保存快照：{out}", flush=True)
                    self._json({"ok": True, "message": f"已保存快照至 {out}"})
                elif path == "/lock_visual":
                    with lock:
                        dets = [d for d in state["detections"] if d.get("pelvis_localization") is not None]
                        cur_q = state["query"]
                    if len(dets) != 1:
                        self._json({"ok": False, "message": f"需恰好检出 1 个目标才能锁定（当前 {len(dets)} 个）"}); return
                    p = dets[0]["pelvis_localization"]
                    with lock:
                        locked_visual["horiz_m"] = p["pelvis_horiz_m"]
                        locked_visual["pelvis_m"] = p["position_m"]
                        locked_visual["query"] = cur_q
                        state["touch_verify"] = f"已锁定视觉按键坐标 (水平骨盆系)：{p['pelvis_horiz_m']} m\n保持骨盆不动，牵右手中指尖轻碰该按键中心后点「与右手中指尖比对误差」"
                    self._json({"ok": True, "message": f"已锁定视觉点 {p['pelvis_horiz_m']} m"})
                elif path == "/compare_touch":
                    with lock:
                        ref_h = locked_visual["horiz_m"]
                    if ref_h is None or tracker is None:
                        self._json({"ok": False, "message": "请先点击「锁定视觉点」并确认 rt/lowstate 正常"}); return
                    pose_now = tracker.pose_at(None)
                    tip_h = np.asarray(pose_now.fingertip_in_horiz_m, dtype=float)
                    vis_h = np.asarray(ref_h, dtype=float)
                    diff_mm = (vis_h - tip_h) * 1000.0
                    norm_mm = float(np.linalg.norm(diff_mm))
                    txt = (
                        f"=== 视觉 vs 右手中指尖实测比对 ===\n"
                        f"视觉定位(水平骨盆): [{vis_h[0]:+.4f}, {vis_h[1]:+.4f}, {vis_h[2]:+.4f}] m\n"
                        f"指尖实触(水平骨盆): [{tip_h[0]:+.4f}, {tip_h[1]:+.4f}, {tip_h[2]:+.4f}] m\n"
                        f"偏差 (视觉 - 指尖): dX={diff_mm[0]:+.1f} mm, dY={diff_mm[1]:+.1f} mm, dZ={diff_mm[2]:+.1f} mm (总={norm_mm:.1f} mm)"
                    )
                    with lock:
                        state["touch_verify"] = txt
                    print(txt, flush=True)
                    self._json({"ok": True, "message": f"比对完成：总误差 {norm_mm:.1f} mm (dX={diff_mm[0]:+.1f}, dY={diff_mm[1]:+.1f}, dZ={diff_mm[2]:+.1f})"})
                else:
                    self.send_error(404)

        class ReuseServer(ThreadingHTTPServer):
            allow_reuse_address = True

        server = ReuseServer(("0.0.0.0", web_port), Handler)
        Thread(target=server.serve_forever, name="chest-sam3-web", daemon=True).start()
        ip = local_ip_hint()
        print(f"\n>>> 高位胸口相机只读视觉定位已启动（零电机指令）：", flush=True)
        print(f"    浏览器打开：http://{ip}:{web_port}", flush=True)
        print(f"    外参文件  ：{extrinsics_path}", flush=True)
        print(f"    初始提示词：{query}", flush=True)
        print("    按 Ctrl+C 退出。\n", flush=True)
        try:
            while not stop_event.is_set():
                sleep(0.5)
        except KeyboardInterrupt:
            pass
        finally:
            stop_event.set()
            worker.join(timeout=2.0)
            server.shutdown()
            server.server_close()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--once", action="store_true", help="单帧只读识别并打印 JSON（不启动网页）")
    mode.add_argument("--live", action="store_true", help="启动实时 SAM 3 浏览器预览界面（默认）")
    parser.add_argument("--query", default=DEFAULT_QUERY, help="SAM 3 文本提示词（默认 blue button）")
    parser.add_argument("--extrinsics", type=Path, default=DEFAULT_EXTRINSICS, help="胸口相机外参 JSON 路径")
    parser.add_argument("--config-endpoint", default=DEFAULT_CONFIG_ENDPOINT, help="PC2 TeleImager GET_DATA 端点")
    parser.add_argument("--interface", default=ROBOT_STATE_INTERFACE, help="G1 DDS 只读网卡")
    parser.add_argument("--offset-mm", nargs=3, type=float, default=[0.0, 0.0, 0.0], metavar=("DX", "DY", "DZ"),
                        help="水平骨盆系下的可选常数偏置补偿（毫米）")
    parser.add_argument("--web-port", type=int, default=8099, help="实时预览 Web 端口（默认 8099）")
    parser.add_argument("--save", action="store_true", help="--once 模式下同步保存图像与 JSON 到 runs/")
    args = parser.parse_args()

    offset_m = tuple(v / 1000.0 for v in args.offset_mm)
    runs_dir = PACKAGE / "runs"
    runs_dir.mkdir(exist_ok=True)

    if args.once:
        save_dir = runs_dir / f"once-{datetime.now().strftime('%Y%m%dT%H%M%S')}" if args.save else None
        result = run_once(
            config_endpoint=args.config_endpoint,
            extrinsics_path=args.extrinsics,
            query=args.query,
            interface=args.interface,
            offset_m=offset_m,
            save_dir=save_dir,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), flush=True)
        return 0

    return run_live_web(
        config_endpoint=args.config_endpoint,
        extrinsics_path=args.extrinsics,
        query=args.query,
        interface=args.interface,
        offset_m=offset_m,
        web_port=args.web_port,
        runs_dir=runs_dir,
    )


if __name__ == "__main__":
    raise SystemExit(main())
