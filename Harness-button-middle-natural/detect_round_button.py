"""用本地 SAM 3 识别 G1 头部画面中的圆形按键，并定位到相机光学系和骨盆系。"""

import argparse
from contextlib import ExitStack
from datetime import datetime
import json
import os
from pathlib import Path
import sys
from time import monotonic, perf_counter, sleep


PACKAGE = Path(__file__).resolve().parent
HOST_MODULE = Path("modules/hpr-bp-g1")
HARNESS = (
    PACKAGE.parent if (PACKAGE.parent / HOST_MODULE).is_dir()
    else Path.home() / "src" / "agent-harness"
)
if agent_root := os.environ.get("HARNESS_BUTTON_AGENT_ROOT"):
    HARNESS = Path(agent_root).resolve()
HEAD_CONFIG = "tcp://192.168.123.164:60000"
HEAD_STREAM = "tcp://192.168.123.164:55555"
QUERY = "round push button"
MAX_RGB_DEPTH_GAP_S = 0.1
ROBOT_STATE_INTERFACE = "enP2p1s0"


class HeadDepthSink:
    def __init__(self, session) -> None:
        self.session = session

    def observe(self, payload: bytes, *, camera: str) -> None:
        self.session.observe_depth(payload)


def next_head_frame(session, previous_rgb_time):
    deadline = monotonic() + 5
    while monotonic() < deadline:
        snapshot = session.head_frame()
        if snapshot.rgb_jpeg is not None and snapshot.rgb_received_at != previous_rgb_time:
            return snapshot
        sleep(0.01)
    raise TimeoutError("5 秒内未收到新的头部相机画面")


def locate_candidates(snapshot, candidates):
    from hpr_bp_g1.prototype.backends.camera import localize_point
    from hpr_bp_g1.prototype.backends.perception import Detection, Frame
    from hpr_bp_g1.prototype.common import ToolFailure
    import cv2

    if not candidates:
        return []

    issues = snapshot.rgbd_errors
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
        result = {
            "box_xyxy": candidate["box"],
            "score": candidate["score"],
            "localization": None,
        }
        if frame is None:
            result["localization_error"] = "，".join(issues)
        else:
            encoded, mask = cv2.imencode(".png", candidate["mask"].astype("uint8") * 255)
            if not encoded:
                result["localization_error"] = "按键分割区域编码失败"
            else:
                target = Detection(box_xyxy=(x0, y0, x1 + 1, y1 + 1), mask_png=mask.tobytes())
                try:
                    geometry = localize_point(snapshot.frame_id, frame, target, pixel=None)
                    result["localization"] = geometry.model_dump(mode="json")
                except ToolFailure as error:
                    result["localization_error"] = error.error.message
        detections.append(result)
    return detections


class Preview:
    def __init__(self) -> None:
        from tkinter import Label, TclError, Tk

        from PIL import Image, ImageTk

        try:
            self.window = Tk()
        except TclError as error:
            raise RuntimeError(f"无法打开预览窗口。{error}") from error

        self.window.title("SAM 3 - 圆形按键三维定位")
        self.label = Label(self.window)
        self.label.pack()
        self.image = Image
        self.image_tk = ImageTk
        self.stop_requested = False
        self.window.protocol("WM_DELETE_WINDOW", self.request_stop)
        for key in ("<Escape>", "<q>", "<Q>"):
            self.window.bind(key, self.request_stop)

    def request_stop(self, _event=None) -> None:
        self.stop_requested = True

    def show(self, rgb) -> bool:
        self.photo = self.image_tk.PhotoImage(self.image.fromarray(rgb), master=self.window)
        self.label.configure(image=self.photo)
        self.window.update()
        return not self.stop_requested

    def close(self) -> None:
        self.window.destroy()


def add_agent_modules():
    for module in ("hpr-bp-g1", "hpr-bp-g1-bridge"):
        directory = str(HARNESS / "modules" / module / "src")
        if directory not in sys.path:
            sys.path.insert(0, directory)


def load_segmenter():
    add_agent_modules()
    import torch

    from hpr_bp_g1.perception.sam3 import Sam3Segmenter

    device = "cuda" if torch.cuda.is_available() else "cpu"
    segmenter = Sam3Segmenter(HARNESS / "data/models/sam3", device=device)
    print(f"正在加载 SAM 3（{device}）", file=sys.stderr, flush=True)
    segmenter.load()
    return segmenter


def detect(*, preview: bool, once: bool = False, output_image: Path | None = None,
           query: str = QUERY, segmenter=None):
    sys.dont_write_bytecode = True
    add_agent_modules()

    import cv2
    import numpy as np

    from hpr_bp_g1_bridge.camera import HeadCameraSource, read_head_config
    from hpr_bp_g1_bridge.receiver import CameraReceiver
    from hpr_bp_g1_bridge.session import BridgeSession
    from hpr_core_bridge_protocol import BridgeError

    try:
        source = read_head_config(HEAD_CONFIG)
    except ValueError as error:
        print(f"读取头部相机标定失败。{error}", file=sys.stderr, flush=True)
        source = HeadCameraSource()

    session = BridgeSession()
    session.configure_head(source)
    try:
        with ExitStack() as cleanup:
            cleanup.callback(session.close)
            receiver = CameraReceiver(session, image_endpoint=source.rgb_endpoint or HEAD_STREAM)
            cleanup.callback(receiver.close)
            receiver.start()
            if source.depth_endpoint is not None and source.depth_shape is not None:
                depth_receiver = CameraReceiver(
                    HeadDepthSink(session), image_endpoint=source.depth_endpoint, stream="depth"
                )
                cleanup.callback(depth_receiver.close)
                depth_receiver.start()

            tracker = None
            pelvis_error = None
            try:
                from hpr_bp_g1.runtime.arm_sdk import lowstate_subscription
                from pelvis import PelvisTracker

                tracker = PelvisTracker()
                cleanup.enter_context(lowstate_subscription(ROBOT_STATE_INTERFACE, tracker.update))
            except (ImportError, OSError, RuntimeError, ValueError, SystemExit) as error:
                tracker = None
                pelvis_error = f"读取腰部状态失败。{error}"
                print(pelvis_error, file=sys.stderr, flush=True)

            previous_rgb_time = next_head_frame(session, None).rgb_received_at
            if segmenter is None:
                segmenter = load_segmenter()
            window = Preview() if preview else None
            if window is not None:
                cleanup.callback(window.close)

            remaining = 3
            while True:
                snapshot = next_head_frame(session, previous_rgb_time)
                previous_rgb_time = snapshot.rgb_received_at
                pose = None
                if tracker is not None:
                    try:
                        pose = tracker.pose_at(previous_rgb_time)
                        pelvis_error = None
                    except (TimeoutError, RuntimeError, ValueError) as error:
                        pelvis_error = str(error)
                bgr = cv2.imdecode(np.frombuffer(snapshot.rgb_jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
                if bgr is None:
                    print("头部相机帧解码失败，等待下一帧", file=sys.stderr, flush=True)
                    continue

                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                started = perf_counter()
                candidates = segmenter.segment(rgb, query)
                inference_ms = round((perf_counter() - started) * 1000, 1)
                detections = locate_candidates(snapshot, candidates)
                for detection in detections:
                    optical = detection["localization"]
                    detection["pelvis_localization"] = None
                    if optical is not None and pose is not None:
                        detection["pelvis_localization"] = pose.locate(optical["position_m"])
                    elif optical is not None:
                        detection["pelvis_localization_error"] = pelvis_error

                result = {
                    "image_size": [bgr.shape[1], bgr.shape[0]],
                    "query": query,
                    "frame_id": snapshot.frame_id,
                    "rgb_received_at": snapshot.rgb_received_at,
                    "depth_received_at": snapshot.depth_received_at,
                    "robot_state": None if pose is None else {
                        "received_at": pose.state_received_at,
                        "state_tick": pose.state_tick,
                        "joint_position_rad": pose.joint_position_rad,
                        "quaternion_wxyz": pose.quaternion_wxyz,
                    },
                    "inference_ms": inference_ms,
                    "detections": detections,
                }
                if once:
                    remaining -= 1
                    located = sum(item["pelvis_localization"] is not None for item in detections)
                    if remaining and located != 1:
                        continue
                    if output_image is not None:
                        with output_image.open("xb") as output:
                            output.write(snapshot.rgb_jpeg)
                    return result
                print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)

                if window is not None:
                    for detection in detections:
                        x0, y0, x1, y1 = detection["box_xyxy"]
                        label = f'{detection["score"]:.2f}'
                        point = detection["pelvis_localization"] or detection["localization"]
                        if point is not None:
                            x, y, z = point["position_m"]
                            label += f' | {point["coordinate_frame"]} ({x:.3f}, {y:.3f}, {z:.3f}) m'
                        cv2.rectangle(rgb, (x0, y0), (x1, y1), (0, 220, 0), 2)
                        cv2.putText(
                            rgb, label, (x0, max(15, y0 - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (0, 220, 0), 1, cv2.LINE_AA,
                        )
                    if not window.show(rgb):
                        break
    except BridgeError as error:
        raise RuntimeError(str(error)) from error


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preview", action="store_true", help="打开标注窗口，按 Q 或 Esc 退出")
    mode.add_argument("--once", action="store_true", help="最多观察三帧，输出一帧定位结果后退出")
    parser.add_argument("--output-image", type=Path, help="在项目目录内保存输出观测的彩色图")
    parser.add_argument("--query", default=QUERY, help="视觉分割提示词")
    args = parser.parse_args()
    if args.output_image is not None:
        args.output_image = args.output_image.resolve()
        if not args.once or not args.output_image.is_relative_to(PACKAGE):
            parser.error("保存单帧图片需要 --once 和项目目录内的路径")
    if args.preview and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        parser.error("显示预览需要图形会话。直接运行脚本可在终端读取识别结果。")

    try:
        result = detect(preview=args.preview, once=args.once, output_image=args.output_image, query=args.query)
        if args.once:
            print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)
    except KeyboardInterrupt:
        return 0
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        print(f"实时识别失败。{error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
