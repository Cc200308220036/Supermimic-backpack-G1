"""从 G1 头部相机连续取帧，用本地 SAM 3 识别圆形按键。"""

import argparse
from collections import deque
import json
import os
from pathlib import Path
import sys
from threading import Condition
from time import perf_counter


HARNESS = Path.home() / "src" / "agent-harness"
HEAD_STREAM = "tcp://192.168.123.164:55555"
QUERY = "round push button"


class LatestFrame:
    """保留最新一帧，模型处理期间到达的旧帧直接丢弃。"""

    def __init__(self) -> None:
        self.frames: deque[bytes] = deque(maxlen=1)
        self.condition = Condition()

    def observe(self, payload: bytes, *, camera: str) -> None:
        with self.condition:
            self.frames.append(payload)
            self.condition.notify()

    def take(self) -> bytes:
        with self.condition:
            if not self.condition.wait_for(lambda: bool(self.frames), timeout=5):
                raise TimeoutError("5 秒内未收到头部相机画面")
            return self.frames.pop()


class Preview:
    def __init__(self) -> None:
        from tkinter import Label, TclError, Tk

        from PIL import Image, ImageTk

        try:
            self.window = Tk()
        except TclError as error:
            raise RuntimeError(f"无法打开预览窗口。{error}") from error

        self.window.title("SAM 3 - round push button")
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


def detect(*, preview: bool) -> None:
    sys.dont_write_bytecode = True
    sys.path[:0] = [
        str(HARNESS / "modules" / module / "src")
        for module in ("hpr-bp-g1-bridge", "hpr-bp-g1")
    ]

    import cv2
    import numpy as np
    import torch

    from hpr_bp_g1.perception.sam3 import Sam3Segmenter
    from hpr_bp_g1_bridge.receiver import CameraReceiver

    frames = LatestFrame()
    receiver = CameraReceiver(frames, image_endpoint=HEAD_STREAM, snapshot_dir=None)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    segmenter = Sam3Segmenter(HARNESS / "data/models/sam3", device=device)
    window = None

    try:
        receiver.start()
        frames.take()
        print(f"正在加载 SAM 3（{device}）", file=sys.stderr, flush=True)
        segmenter.load()
        if preview:
            window = Preview()
        while True:
            jpeg = frames.take()
            bgr = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                print("头部相机帧解码失败，等待下一帧", file=sys.stderr, flush=True)
                continue

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            started = perf_counter()
            candidates = segmenter.segment(rgb, QUERY)
            result = {
                "image_size": [bgr.shape[1], bgr.shape[0]],
                "inference_ms": round((perf_counter() - started) * 1000, 1),
                "detections": [
                    {"box_xyxy": candidate["box"], "score": candidate["score"]}
                    for candidate in candidates
                ],
            }
            print(json.dumps(result), flush=True)

            if window is not None:
                for candidate in candidates:
                    x0, y0, x1, y1 = candidate["box"]
                    cv2.rectangle(rgb, (x0, y0), (x1, y1), (0, 220, 0), 2)
                    cv2.putText(
                        rgb, f'{candidate["score"]:.2f}', (x0, max(15, y0 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 0), 1, cv2.LINE_AA,
                    )
                if not window.show(rgb):
                    break
    finally:
        receiver.close()
        if window is not None:
            window.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true", help="打开标注窗口，按 Q 或 Esc 退出")
    args = parser.parse_args()
    if args.preview and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        parser.error("显示预览需要图形会话。直接运行脚本可在终端读取识别结果。")

    try:
        detect(preview=args.preview)
    except KeyboardInterrupt:
        return 0
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        print(f"实时识别失败。{error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
