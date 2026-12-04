"""保存点写完后逐一进行站姿、六档直行与停车评测。"""

import argparse
import json
import os
from pathlib import Path
import select
import subprocess
import sys


def evaluate_saved(run, training_pid):
    design = json.loads((run / "训练参数.json").read_text())
    interval = design["shared"]["save_interval"]
    output = run / "evaluation"
    output.mkdir(exist_ok=True)
    summary = {}
    failures = []
    with os.fdopen(os.pidfd_open(training_pid), "rb", buffering=0) as process:
        step = 0
        total = None
        while total is None or step < total:
            step += interval
            name = f"step-{step:06d}"
            checkpoint = run / "checkpoints" / name
            while not (checkpoint / "metadata.json").is_file():
                if select.select([process], [], [], 5)[0] and not (checkpoint / "metadata.json").is_file():
                    raise RuntimeError(f"训练进程已退出，尚缺 {name}")
            total = json.loads((checkpoint / "metadata.json").read_text())["runner"]["max_iterations"]
            directory = output / name
            directory.mkdir(exist_ok=True)
            report = directory / "站立起步对照.json"
            if not report.is_file():
                print(f"开始评测 {name}", flush=True)
                with (directory / "评测.log").open("a") as log:
                    result = subprocess.run(
                        [sys.executable, "-u", str(Path(__file__).with_name("standing_start.py")),
                         str(run), "--step", str(step)], stdout=log, stderr=subprocess.STDOUT,
                    )
                if result.returncode:
                    failures.append(name)
                    print(f"{name} 评测退出码 {result.returncode}", flush=True)
                    continue
            summary[name] = json.loads(report.read_text())["本轮判定"][name]
            temporary = output / "评测汇总.tmp"
            temporary.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
            temporary.replace(output / "评测汇总.json")
            print(f"{name} 已评测 {summary[name]['分项']}", flush=True)
    if failures:
        raise RuntimeError(f"需复查的保存点评测 {failures}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("training_pid", type=int)
    args = parser.parse_args()
    evaluate_saved(args.run.resolve(strict=True), args.training_pid)
