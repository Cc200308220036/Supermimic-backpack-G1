"""从正式 A483 入口记录每次成功写入及新目标首次写入的时间。"""

from array import array
import json
from pathlib import Path
import sys
from time import monotonic_ns
from unittest.mock import patch

import numpy as np

from . import a483, robot_runtime as runtime


def run(folder):
    call_begin_ns = array("q")
    call_return_ns = array("q")
    first_write_ns = array("q")
    steps = array("q")
    phases = []
    run_folder = None
    send = runtime.MotorWriter.send
    target_written = a483.A483Trial.target_written
    create_folder = a483.run_folder

    def measure_send(writer, frame):
        begin = monotonic_ns()
        result = send(writer, frame)
        end = monotonic_ns()
        call_begin_ns.append(begin)
        call_return_ns.append(end)
        return result

    def measure_target(trial, phase, step, sent_ns):
        first_write_ns.append(sent_ns)
        steps.append(step)
        phases.append(phase or "")
        return target_written(trial, phase, step, sent_ns)

    def capture_folder(kind):
        nonlocal run_folder
        run_folder = create_folder(kind)
        return run_folder

    try:
        with (
            patch.object(runtime.MotorWriter, "send", measure_send),
            patch.object(a483.A483Trial, "target_written", measure_target),
            patch.object(a483, "run_folder", capture_folder),
        ):
            a483.main()
    finally:
        np.savez_compressed(
            folder / "actual-writes.npz",
            call_begin_ns=np.asarray(call_begin_ns),
            call_return_ns=np.asarray(call_return_ns),
            first_write_ns=np.asarray(first_write_ns),
            step=np.asarray(steps),
            phase=np.asarray(phases, dtype=str),
        )
        report = {
            "run_folder": str(run_folder) if run_folder is not None else None,
            "successful_writes": len(call_return_ns),
            "new_targets": len(first_write_ns),
        }
        summary = json.dumps(report, ensure_ascii=False, indent=2)
        (folder / "actual-meta.json").write_text(summary + "\n")
        print(summary, flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("请提供发令测量目录")
    output = Path(sys.argv.pop(1)).resolve()
    if not output.is_dir():
        raise SystemExit(f"发令测量目录不存在 {output}")
    run(output)
