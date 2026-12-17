"""中位视觉按键的机上只读预检和遥控入口。"""

import argparse
from contextlib import contextmanager
from functools import partial
import json
from pathlib import Path
import sys
from tempfile import mkdtemp
from threading import Event

from plan_button import MOTION, PACKAGE, REFERENCES, save_json
from vision_worker import warm_vision_worker


def capture_for_operator(capture, planner, anchor_pose, folder, *, stop):
    try:
        folder.mkdir(parents=True)
        observation = capture(folder / "frame.jpg", stop=stop)
        save_json(folder / "observation.json", observation)
        if stop.is_set():
            raise RuntimeError("本次遥控会话已停止")
        anchor_q, anchor_base = anchor_pose
        info = planner.anchor_observation(anchor_q, anchor_base, observation)
        info["observation_dir"] = str(folder)
        save_json(folder / "target.json", info)
        return info
    except (OSError, KeyError, TypeError) as error:
        raise RuntimeError(str(error)) from error


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--execute", action="store_true", help="预检通过后等待操作员按遥控器接管")
    parser.add_argument("--gravity-feedforward", action="store_true", help="启用中位右肩俯仰和右肘重力前馈")
    parser.add_argument("--recompute-arm", action="store_true", help="使用重算后的中位右臂按压姿态")
    parser.add_argument("--shoulder-roll-feedforward", action="store_true", help="在重力前馈中加入右肩侧摆")
    parser.add_argument("--full-arm-feedforward", action="store_true",
                        help="启用右臂七轴重力前馈，右肩俯仰和侧摆按模型值的 100%% 补偿")
    args = parser.parse_args()
    if (args.shoulder_roll_feedforward or args.full_arm_feedforward) and not args.gravity_feedforward:
        parser.error("--shoulder-roll-feedforward 和 --full-arm-feedforward 需要与 --gravity-feedforward 一起使用")

    sys.path.insert(0, str(MOTION / "G1_work"))
    from button_deployment.__main__ import BUNDLE, LIMITS, MODEL
    from button_deployment.live_planner import (
        INPUT_CPU, PLANNER_CPUS, LiveTargetCoordinator, LiveTargetPlanner, control_affinity_guard,
    )
    from detect_round_button import ROBOT_STATE_INTERFACE
    from standing_handover_fixed import a483

    runs = PACKAGE / "runs"
    runs.mkdir(exist_ok=True)
    run = Path(mkdtemp(prefix="middle-remote-", dir=runs))
    reference = REFERENCES["middle"]
    summary = {
        "run_dir": str(run),
        "reference": reference,
        "execute": args.execute,
        "gravity_feedforward": args.gravity_feedforward,
        "shoulder_roll_feedforward": args.shoulder_roll_feedforward,
        "full_arm_feedforward": args.full_arm_feedforward,
        "recompute_arm": args.recompute_arm,
    }
    print(f"本次记录 {run}", flush=True)
    try:
        with LiveTargetPlanner(
            reference, LIMITS, cpu_affinity=PLANNER_CPUS, gravity_feedforward=args.gravity_feedforward,
            recompute_arm=args.recompute_arm, shoulder_roll_feedforward=args.shoulder_roll_feedforward,
            full_arm_feedforward=args.full_arm_feedforward,
        ) as planner:
            package = a483.A483Package(BUNDLE, LIMITS)
            trial = a483.A483Trial(package, planner.base_clip(package), repeat=args.execute, live_target=True)

            stop_event = Event()

            @contextmanager
            def operator_context(folder):
                print("正在预热视觉模型，完成后进入遥控等待。", flush=True)
                with warm_vision_worker(folder, PLANNER_CPUS) as capture:
                    with LiveTargetCoordinator(
                        trial, planner, reference_name=reference, input_cpu=INPUT_CPU,
                        log_path=folder / "live_targets.jsonl", vision_dir=folder / "live_vision",
                        vision_capture=partial(capture_for_operator, capture, planner), stop_event=stop_event,
                    ):
                        yield

            with control_affinity_guard():
                a483.run_trial(
                    package, trial, MODEL, ROBOT_STATE_INTERFACE, execute=args.execute,
                    output_folder=run, drive_context=operator_context if args.execute else None,
                    stop_event=stop_event,
                )
    except (AssertionError, OSError, RuntimeError, SystemExit, ValueError) as error:
        summary["error"] = str(error)

    shadow = run / "shadow.json"
    summary["robot_preflight_ready"] = shadow.is_file() and json.loads(shadow.read_text())["ready"]
    save_json(run / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))
    return int(not summary["robot_preflight_ready"] or "error" in summary)


if __name__ == "__main__":
    raise SystemExit(main())
