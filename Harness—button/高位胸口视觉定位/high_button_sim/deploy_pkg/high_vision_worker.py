"""高位遥控会话的独立胸口相机（chest_camera）SAM 3 视觉预热与按需取帧进程。"""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from multiprocessing import get_context
import os
from pathlib import Path
from time import monotonic


DEFAULT_QUERY = "blue button"


def serve_high_vision(connection, log_path, cpus, query, offset_m, extrinsics_path, config_endpoint, interface):
    with connection, Path(log_path).open("w", encoding="utf-8") as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        try:
            os.sched_setaffinity(0, set(cpus))
            os.sched_setscheduler(0, os.SCHED_OTHER, os.sched_param(0))
            os.nice(5)

            import numpy as np

            from chest_camera import read_camera_config
            from chest_pelvis import ChestPelvisTracker
            from detect_high_button import (
                ChestDepthSink,
                PACKAGE,
                add_agent_modules,
                capture_single_frame,
                load_segmenter,
                next_chest_frame,
            )

            add_agent_modules()
            from hpr_bp_g1.runtime.arm_sdk import lowstate_subscription
            from hpr_bp_g1_bridge.receiver import CameraReceiver
            from hpr_bp_g1_bridge.session import BridgeSession

            source, cam_meta = read_camera_config(config_endpoint, camera_key="chest_camera")
            if source.calibration is None:
                raise ValueError("胸口相机配置缺少彩色图标定")

            segmenter = load_segmenter()
            empty_image = np.zeros((source.calibration.height, source.calibration.width, 3), dtype=np.uint8)
            segmenter.segment(empty_image, query)

            session = BridgeSession()
            session.configure_head(source)
            with ExitStack() as cleanup:
                cleanup.callback(session.close)
                rgb_rx = CameraReceiver(session, image_endpoint=source.rgb_endpoint)
                cleanup.callback(rgb_rx.close)
                rgb_rx.start()
                if source.depth_endpoint is not None and source.depth_shape is not None:
                    depth_rx = CameraReceiver(
                        ChestDepthSink(session), image_endpoint=source.depth_endpoint, stream="depth"
                    )
                    cleanup.callback(depth_rx.close)
                    depth_rx.start()

                tracker = ChestPelvisTracker(Path(extrinsics_path), horiz_offset_m=offset_m)
                cleanup.enter_context(lowstate_subscription(interface, tracker.update))
                # Confirm one live RGB frame arrives before reporting ready
                next_chest_frame(session, None, timeout_s=8.0)

                print(
                    f"胸口视觉预热完成（query='{query}', serial={cam_meta.get('serial_number')}, "
                    f"CPU={sorted(os.sched_getaffinity(0))}）",
                    flush=True,
                )
                connection.send(("ready", None))

                while True:
                    try:
                        path = Path(connection.recv()).resolve()
                    except EOFError:
                        return
                    try:
                        if not path.is_relative_to(PACKAGE):
                            raise ValueError("胸口相机图像需保存在 Harness-button-high-chest 内")
                        result = capture_single_frame(
                            session=session,
                            tracker=tracker,
                            segmenter=segmenter,
                            cam_meta=cam_meta,
                            extrinsics_path=Path(extrinsics_path),
                            query=query,
                            output_image=path,
                        )
                    except Exception as error:
                        connection.send(("error", str(error)))
                    else:
                        connection.send(("observation", result))
        except Exception as error:
            try:
                connection.send(("error", str(error)))
            except OSError:
                pass
            return


def receive(connection, *, timeout: float, stop=None):
    deadline = monotonic() + timeout
    while True:
        if stop is not None and stop.is_set():
            raise RuntimeError("本次遥控会话已停止")
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError(f"等待胸口视觉进程超过 {timeout} 秒")
        if connection.poll(min(remaining, 0.05)):
            try:
                return connection.recv()
            except EOFError as error:
                raise RuntimeError("胸口视觉进程已退出") from error


@contextmanager
def warm_high_vision_worker(
    folder: Path,
    cpus,
    *,
    query: str = DEFAULT_QUERY,
    offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    extrinsics_path: Path | None = None,
    config_endpoint: str = "tcp://192.168.123.164:60000",
    interface: str = "enP2p1s0",
):
    from detect_high_button import DEFAULT_EXTRINSICS

    ext_path = DEFAULT_EXTRINSICS if extrinsics_path is None else Path(extrinsics_path)
    log_path = folder / "vision_worker.log"
    context = get_context("spawn")
    parent, child = context.Pipe()
    process = context.Process(
        target=serve_high_vision,
        args=(
            child,
            log_path,
            tuple(cpus),
            str(query),
            tuple(float(v) for v in offset_m),
            str(ext_path),
            str(config_endpoint),
            str(interface),
        ),
        name="high-button-vision",
    )
    try:
        process.start()
    except BaseException:
        parent.close()
        raise
    finally:
        child.close()

    try:
        kind, result = receive(parent, timeout=90)
        if kind != "ready":
            raise RuntimeError(f"胸口视觉预热失败：{result}。查看 {log_path}")

        def capture(output_image: Path, *, stop):
            if parent.closed:
                raise RuntimeError("胸口视觉会话已结束")
            if stop.is_set():
                raise RuntimeError("本次遥控会话已停止")
            try:
                parent.send(str(output_image))
                kind, result = receive(parent, timeout=90, stop=stop)
            except (OSError, RuntimeError):
                parent.close()
                raise
            if kind != "observation" or not isinstance(result, dict):
                raise RuntimeError(f"胸口视觉取帧失败：{result}。查看 {log_path}")
            return result

        yield capture
    finally:
        parent.close()
        process.join(timeout=0.5)
        if process.is_alive():
            process.terminate()
            process.join(timeout=1)
        if process.is_alive():
            process.kill()
            process.join()
