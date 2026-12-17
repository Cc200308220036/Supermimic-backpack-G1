"""固定闭环观测，仅改变模型看到的右臂参考窗口。"""
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

OUT = Path(__file__).resolve().parent
RUN = OUT.parent
sys.path.insert(0, str(RUN))
from simulate import ARM, BUNDLE, LIMITS, PRESS_FIRST, PRESS_LAST, StandingModel, a483, run
from button_deployment.__main__ import load_calibrated_clip


def main():
    package = a483.A483Package(BUNDLE, LIMITS)
    _, source, _ = load_calibrated_clip(package, "mid_button_push_002__A484")
    net_target = StandingModel.target
    gathered = []
    n = len(a483.NAMES)

    def compare_goals(control, ref, base, infer):
        target = net_target(control, ref, base, infer)
        if not isinstance(ref, a483.ActionReference):
            return target

        frame = ref.frame
        goal = ref.goal(control.goal_frames, base)
        nodes = np.minimum(frame + ref.offsets, len(ref.joints) - 1)
        all_goal = goal.reshape(len(nodes), -1)
        original = all_goal.copy()
        original[:, np.r_[ARM, n + ARM]] = source.original_joints[np.ix_(nodes, np.r_[ARM, n + ARM])]
        held = all_goal.copy()
        held[:, ARM] = ref.joints[frame, ARM]
        held[:, n + ARM] = 0.
        frame_pos_only = all_goal.copy()
        frame_pos_only[:, n + ARM] = original[:, n + ARM]
        hist = np.stack(control.history)[None]

        def target_for(goal):
            return control.offset + control.scale * infer(hist, goal.ravel()[None])

        repeated = target_for(all_goal)
        np.testing.assert_array_equal(repeated, target)
        gathered.append((frame + 1, source.original_joints[frame, ARM], ref.joints[frame, ARM],
                         target_for(original), target, target_for(held), target_for(frame_pos_only)))
        return target

    with TemporaryDirectory(prefix="reference-probe.") as test_run, patch.object(StandingModel, "target", compare_goals):
        out = Path(test_run)
        run(RUN / "右臂参考.npz", RUN / "锚定姿态.npz", out)
        with np.load(out / "执行记录.npz") as checked, np.load(RUN / "执行记录.npz") as original:
            np.testing.assert_array_equal(checked["motor_target"], original["motor_target"])
            np.testing.assert_array_equal(checked["measured_q"], original["measured_q"])

    frames, source_arm, replaced_arm, source_target, replaced_target, held_target, fixed_velocity_target = (
        np.asarray(part) for part in zip(*gathered, strict=True)
    )
    holding = (frames >= PRESS_FIRST) & (frames <= PRESS_LAST)
    names = np.asarray(a483.NAMES)
    other = np.setdiff1d(np.arange(n), ARM)

    def describe(x):
        return np.degrees(np.median(x[holding], axis=0)).round(3).tolist()

    report = dict(
        frame_count=len(frames), planar_goal_overlays_applied=False,
        lookahead_s=(package.layout["goal_reference_frames"] - 1)
        * package.layout["goal_reference_stride"] * package.dt,
        arm_joint_names=names[ARM].tolist(),
        original_ref_deg=describe(source_arm), replaced_ref_deg=describe(replaced_arm),
        output_with_replaced_ref_deg=describe(replaced_target[:, ARM]),
        output_with_original_ref_same_feedback_deg=describe(source_target[:, ARM]),
        shift_in_ref_deg=describe(replaced_arm - source_arm),
        shift_in_output_deg=describe((replaced_target - source_target)[:, ARM]),
        output_shift_with_held_future_deg=describe((held_target - replaced_target)[:, ARM]),
        output_shift_with_original_ref_dq_deg=describe((fixed_velocity_target - replaced_target)[:, ARM]),
        other_joint_output_rms_shift_deg=float(np.sqrt(np.mean(
            np.degrees((replaced_target - source_target)[holding][:, other]) ** 2
        ))),
    )
    (OUT / "冻结观测对照.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    np.savez_compressed(OUT / "冻结观测逐帧.npz", frames=frames, names=names, arm=ARM,
                        source_arm=source_arm, replaced_arm=replaced_arm,
                        source_target=source_target, replaced_target=replaced_target,
                        held_target=held_target, fixed_velocity_target=fixed_velocity_target)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
