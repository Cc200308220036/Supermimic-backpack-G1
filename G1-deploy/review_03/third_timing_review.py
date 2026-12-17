"""从 G1 已保存日志重算时序，并复验本地交接和慢写替身。"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from review_02.second_review_checks import (
    model_manifest,
    probe_drive,
    probe_feedback,
    probe_mode,
    probe_shadow,
)


def quantiles_ms(samples):
    return np.quantile(np.asarray(samples) / 1e6, [0.5, 0.95, 0.99, 1.0]).tolist()


def historical(field):
    result = []
    for path in sorted((field / "runs").glob("*/shadow.npz")):
        events = [json.loads(line) for line in (path.parent / "events.jsonl").read_text().splitlines()]
        drive = path.parent / "driven_joints.jsonl"
        with np.load(path, allow_pickle=False) as data:
            begin, received, compute, elapsed = (data[k] for k in
                ("time_ns", "state_received_ns", "compute_ns", "cycle_ns"))
            late = elapsed - compute
            over = np.flatnonzero(elapsed >= 20_000_000)
            assert len(begin) == len(received) == len(compute) == len(elapsed)
            result.append(dict(
                source="g1_historical", run=path.parent.name, frames=len(begin),
                period_ms=quantiles_ms(np.diff(begin)), compute_ms=quantiles_ms(compute),
                late_ms=quantiles_ms(late), complete_ms=quantiles_ms(elapsed),
                state_age_ms=quantiles_ms(begin - received),
                duplicate_state_receive_times=int(np.count_nonzero(np.diff(received) == 0)),
                late_frames=[
                    dict(index=int(i), late_ns=int(late[i]), compute_ns=int(compute[i]),
                         complete_ns=int(elapsed[i]), state_age_ns=int(begin[i] - received[i]),
                         sample_begin_ns=int(begin[i]), state_received_ns=int(received[i]))
                    for i in over
                ],
                drive_log_bytes=drive.stat().st_size if drive.is_file() else None,
                motor_first_frame_events=sum(event["event"] == "first_motor_frame" for event in events),
                events=events,
            ))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--field-copy", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    timing = []
    cases = ("selected_state_rejected", "release_failed", "release_timeout", "operator_stopped",
             "source_changed_before_release", "source_changed", "old_source", "not_quiet",
             "official_reappears", "first_write_failed", "log_full_after_release", "log_write_failed_after_release")
    handover = [probe_drive(args.field_copy, case, timing) for case in cases]
    sending = []
    for delay in (100_000, 1_000_000, 2_000_000, 5_000_000, 41_000_000):
        rows = []
        case = "stale_target_after_write" if delay > 5_000_000 else "slow_writer"
        result = probe_drive(args.field_copy, case, rows, slow_write_ns=delay)
        starts = [row["publish_begin_ns"] for row in rows]
        sending.append(dict(source="mock_clock", injected_write_ns=delay, result=result,
                            start_intervals_ns=np.diff(starts).tolist(), samples=rows))
    mode = probe_mode()
    feedback = probe_feedback(args.field_copy)
    shadow = probe_shadow(args.field_copy, timing)
    assert not any(name in sys.modules for name in ("cyclonedds", "unitree_sdk2py"))
    report = dict(historical=historical(args.field_copy), mock_handover=handover, mock_sends=sending,
                  mock_mode=mode, mock_feedback=feedback, mock_shadow=shadow, mock_timing=timing)
    (args.output / "third_timing_evidence.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    manifest = model_manifest(args.field_copy)
    manifest["snapshot"] = "第三轮从 G1 指定目录逐项只读取得，关联两段 2026 年 12 月 5 日记录"
    manifest["g1_runtime_observed"] = dict(
        architecture="aarch64", kernel="6.8.12-1021-tegra", system_python="3.12.3",
        verified_interpreter="/home/jeir/src/agent-harness/.pixi/envs/backpack/bin/python",
        python="3.12.16", onnxruntime="1.32.0", numpy="2.3.5", cyclonedds="0.10.5",
        unitree_sdk2py="1.0.1", confirmation="只读检查解释器版本及已安装包元信息",
        firmware="未取得", active_controller="筛选进程列表无匹配项，控制归属未查验",
    )
    (args.output / "MODEL_MANIFEST_V2.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print("历史样本", sum(record["frames"] for record in report["historical"]))
    print("替身发送", [(item["injected_write_ns"], item["start_intervals_ns"]) for item in sending])
    print("交接替身", [(case["case"], case["stage"], case["sends"]) for case in handover])


if __name__ == "__main__":
    main()
