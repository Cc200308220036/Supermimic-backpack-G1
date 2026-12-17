"""在模型输入端尝试与已测指尖误差反向的小幅参考修正。"""
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE))
from replan_reference import ReferenceArm, make_waypoints
from simulate import ARM, BUNDLE, LIMITS, a483, load_calibrated_clip, run
from standing_handover_fixed.control import smoothstep


def main():
    pkg = a483.A483Package(BUNDLE, LIMITS)
    entry, clip, _ = load_calibrated_clip(pkg, "mid_button_push_002__A484")
    with np.load(BASE / "右臂参考.npz", allow_pickle=False) as data:
        saved = {key: value for key, value in data.items()}
    with np.load(BASE / "真机右臂参考.npz", allow_pickle=False) as data:
        preferred = data["joint_position_rad"][:, ARM].copy()
    original = clip.original_joints[:, :len(a483.NAMES)]
    seed = original[:, ARM].copy()
    kin = ReferenceArm(original, clip.heading_for(np.eye(3)) @ clip.orientations,
                       BASE / "fingertip_kinematics.xml")
    goals, weights, span = make_waypoints(saved["target_xyz"], kin.positions(seed), entry)
    np.testing.assert_allclose(goals, saved["planned_tip_xyz"], rtol=0, atol=1e-9)
    _, aligned, _, first, last, withdraw, _ = span
    frames = np.arange(len(original))
    blend = smoothstep((frames - (aligned - 20)) / (first - (aligned - 20)))
    blend *= 1. - smoothstep((frames - last) / (withdraw - last))
    offset = np.array([0., -.020, .020])
    planned = goals + blend[:, None] * offset
    limits = np.broadcast_to(pkg.soft_limits[ARM], (len(original), len(ARM), 2))
    q = kin.solve(preferred, seed, planned, weights, limits, pkg.motor.step_limit, span, lift_step=.04)
    poses = kin.positions(q)
    assert np.linalg.norm(poses[first:last+1] - planned[first:last+1], axis=1).max() < .002
    saved["joint_position_rad"][:, ARM] = q
    saved["reference_tip_xyz"] = poses
    saved["planned_tip_xyz"] = planned
    folder = HERE / "参考偏移20毫米"
    folder.mkdir(exist_ok=True)
    reference = folder / "右臂参考.npz"
    np.savez_compressed(reference, **saved)
    run(reference, BASE / "锚定姿态.npz", folder)
    for folder_name,p in [("原闭环", BASE), ("偏移20毫米", folder)]:
        stat=json.loads((p/"summary.json").read_text())
        print(folder_name, {key:stat[key] for key in ("median_press_actual_y_mm", "median_press_actual_z_mm",
                                                      "median_press_actual_yz_mm", "max_press_travel_mm")})


if __name__ == "__main__":
    main()
