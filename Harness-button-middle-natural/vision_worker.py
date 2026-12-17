"""中位遥控会话的独立视觉进程。"""

from contextlib import contextmanager
from multiprocessing import get_context
import os
from pathlib import Path
from time import monotonic


QUERY = "blue button"


def serve_vision(connection, log_path, cpus):
    with connection, Path(log_path).open("w", encoding="utf-8") as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        try:
            os.sched_setaffinity(0, set(cpus))
            os.sched_setscheduler(0, os.SCHED_OTHER, os.sched_param(0))
            os.nice(5)

            import numpy as np

            from detect_round_button import HEAD_CONFIG, PACKAGE, add_agent_modules, detect, load_segmenter

            add_agent_modules()
            from hpr_bp_g1_bridge.camera import read_head_config

            calibration = read_head_config(HEAD_CONFIG).calibration
            if calibration is None:
                raise ValueError("相机配置缺少彩色图标定")

            segmenter = load_segmenter()
            empty_image = np.zeros((calibration.height, calibration.width, 3), dtype=np.uint8)
            segmenter.segment(empty_image, QUERY)
            print(f"视觉预热完成，CPU {sorted(os.sched_getaffinity(0))}", flush=True)
            connection.send(("ready", None))
        except Exception as error:
            connection.send(("error", str(error)))
            return

        while True:
            try:
                path = Path(connection.recv()).resolve()
            except EOFError:
                return
            try:
                if not path.is_relative_to(PACKAGE):
                    raise ValueError("相机图像需保存在 Harness-button 内")
                result = detect(
                    preview=False, once=True, output_image=path, query=QUERY, segmenter=segmenter,
                )
            except Exception as error:
                connection.send(("error", str(error)))
            else:
                connection.send(("observation", result))


def receive(connection, *, timeout, stop=None):
    deadline = monotonic() + timeout
    while True:
        if stop is not None and stop.is_set():
            raise RuntimeError("本次遥控会话已停止")
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError(f"等待视觉进程超过 {timeout} 秒")
        if connection.poll(min(remaining, 0.05)):
            try:
                return connection.recv()
            except EOFError as error:
                raise RuntimeError("视觉进程已退出") from error


@contextmanager
def warm_vision_worker(folder, cpus):
    log_path = folder / "vision_worker.log"
    context = get_context("spawn")
    parent, child = context.Pipe()
    process = context.Process(
        target=serve_vision, args=(child, log_path, tuple(cpus)), name="button-vision",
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
            raise RuntimeError(f"视觉预热失败。{result}。查看 {log_path}")

        def capture(output_image, *, stop):
            if parent.closed:
                raise RuntimeError("视觉会话已结束")
            if stop.is_set():
                raise RuntimeError("本次遥控会话已停止")
            try:
                parent.send(str(output_image))
                kind, result = receive(parent, timeout=90, stop=stop)
            except (OSError, RuntimeError):
                # 中断请求后关闭连接，下一次取帧可避免读到上一次的返回。
                parent.close()
                raise
            if kind != "observation" or not isinstance(result, dict):
                raise RuntimeError(f"视觉取帧失败。{result}。查看 {log_path}")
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
