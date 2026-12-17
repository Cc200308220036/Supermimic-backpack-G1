"""为 A021 的首尾姿态留出手腕和手掌空间，保持原始腿部参考。"""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np

from run import SOURCE, a483, align_sim
from standing_handover_fixed.control import smoothstep


def repair(output):
    output.mkdir(parents=True)
    bundle = a483.HERE / "assets/standing.npz"
    with patch.object(align_sim.scene, "BUNDLE", bundle):
        package, controller, _, data, _ = align_sim.scene.build_scene()
    model = controller.model
    with np.load(SOURCE, allow_pickle=False) as original:
        ref = dict(original)
    np.testing.assert_array_equal(ref["joint_names"], a483.NAMES)
    q = ref["joint_pos"].copy()
    fps = float(ref["fps"])
    times = np.arange(len(q)) / fps
    ramp = [1 - smoothstep((elapsed - .4) / .3) for elapsed in (times, times[-1] - times)]
    minimum_gap = .005
    changes = {}

    for side, outward in (("left", 1), ("right", -1)):
        joint = a483.NAMES.index(f"{side}_shoulder_roll_joint")
        arms = [model.geom(f"robot/{side}_{part}_collision").id for part in ("wrist", "hand")]
        legs = [model.geom(f"robot/{side}_{part}_collision").id for part in ("hip", "thigh")]

        def gaps(frames):
            distances = []
            for frame in frames:
                data.qpos[:3] = ref["root_pos_w"][frame]
                data.qpos[3:7] = ref["root_quat_w"][frame]
                data.qpos[controller.qpos] = q[frame]
                mujoco.mj_kinematics(model, data)
                distances.append(min(mujoco.mj_geomDistance(model, data, arm, leg, .1, None)
                                     for arm in arms for leg in legs))
            return np.asarray(distances)

        original_angle = q[:, joint].copy()
        changes[side] = {}
        for label, weights, endpoint in zip(("start", "finish"), ramp, (0, len(q)-1), strict=True):
            boundary = np.flatnonzero(weights == 1)
            original_gap = gaps(boundary)
            affected = weights > 0
            for degrees in np.arange(0, 12.25, .25):
                q[affected, joint] = original_angle[affected] + outward * np.deg2rad(degrees) * weights[affected]
                if np.any((q[:, joint] < package.soft_limits[joint, 0])
                          | (q[:, joint] > package.soft_limits[joint, 1])):
                    raise ValueError(f"{side} {label} 肩部角度超出软限位")
                adjusted_gap = gaps(boundary)
                if adjusted_gap.min() >= minimum_gap:
                    break
            else:
                raise ValueError(f"{side} {label} 的参考手腕和髋部距离不足")
            changes[side][label] = {
                "shoulder_roll_outward_deg": float(degrees),
                "boundary_min_gap_before_mm": float(1000 * original_gap.min()),
                "boundary_min_gap_after_mm": float(1000 * adjusted_gap.min()),
                "endpoint_gap_after_mm": float(1000 * gaps([endpoint])[0]),
            }
        middle = np.flatnonzero((ramp[0] == 0) & (ramp[1] == 0))
        changes[side]["unaltered_middle_min_gap_mm"] = float(1000 * gaps(middle).min())

    delta = q - ref["joint_pos"]
    ref["joint_pos"] = q
    ref["joint_vel"] += np.gradient(delta, 1 / fps, axis=0)
    reference = output / "walk_forward_start_001__A021_adjusted.npz"
    np.savez_compressed(reference, **ref)
    report = {"original": str(SOURCE), "adjusted": str(reference), "frames": len(q),
              "boundary_duration_s": .4, "blend_duration_s": .3, "changes": changes}
    (output / "clearance.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    repair(parser.parse_args().output)
