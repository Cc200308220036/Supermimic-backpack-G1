"""固定键位和 PD，重算一条偏好原示范关节姿态的右臂参考。"""
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE))
from replan_reference import ReferenceArm, make_waypoints
from simulate import ARM, BUNDLE, LIMITS, PRESS_FIRST, PRESS_LAST, a483, load_calibrated_clip, run


def main():
    pkg = a483.A483Package(BUNDLE, LIMITS)
    entry, clip, _ = load_calibrated_clip(pkg, "mid_button_push_002__A484")
    with np.load(BASE / "右臂参考.npz", allow_pickle=False) as data:
        saved = {key: value for key, value in data.items()}
    original = clip.original_joints[:, :len(a483.NAMES)].copy()
    preferred = original[:, ARM].copy()
    model = ReferenceArm(original, clip.heading_for(np.eye(3)) @ clip.orientations,
                         BASE / "fingertip_kinematics.xml")
    goals, weights, span = make_waypoints(saved["target_xyz"], model.positions(preferred), entry)
    limits = np.broadcast_to(pkg.soft_limits[ARM], (len(original), len(ARM), 2))
    refined = model.solve(preferred, preferred, goals, weights, limits, pkg.motor.step_limit,
                          span, lift_step=.04)
    path = model.positions(refined)
    np.testing.assert_allclose(goals, saved["planned_tip_xyz"], rtol=0, atol=1e-9)
    hold = slice(PRESS_FIRST - 1, PRESS_LAST)
    ref_yz_mm = np.linalg.norm((path - goals)[hold, 1:], axis=1) * 1000
    assert ref_yz_mm.max() < 2.
    current = saved["joint_position_rad"].copy()
    prior_rms = float(np.sqrt(np.mean(np.degrees(current[:, ARM] - preferred) ** 2)))
    next_rms = float(np.sqrt(np.mean(np.degrees(refined - preferred) ** 2)))
    saved["joint_position_rad"][:, ARM] = refined
    other = np.setdiff1d(np.arange(original.shape[1]), ARM)
    np.testing.assert_array_equal(saved["joint_position_rad"][:, other], current[:, other])
    saved["reference_tip_xyz"] = path
    folder = HERE / "优先接近原示范"
    folder.mkdir(exist_ok=True)
    reference = folder / "右臂参考.npz"
    np.savez_compressed(reference, **saved)
    print("全段参考相对示范七轴角度偏差均方根（度）", prior_rms, next_rms)
    run(reference, BASE / "锚定姿态.npz", folder)
    stats = json.loads((folder / "summary.json").read_text())
    print("按压段仿真实际键面内偏差中位数", stats["median_press_actual_yz_mm"])


if __name__ == "__main__":
    main()
