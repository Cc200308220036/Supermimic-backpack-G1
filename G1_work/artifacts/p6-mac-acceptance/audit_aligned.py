import collections
import json
from pathlib import Path

import numpy as np

roots = [
    "p5-multi-refine-20261125/evaluation-p6-aligned-20261125-seed-42-iter-002048-full",
    "p5-multi-refine-20261125/evaluation-p6-aligned-repeat-20261125-seed-42-iter-002048-full",
    "p5-multi-refine-20261125/evaluation-p6-aligned-20261125-seed-43-iter-002048-full",
    "p5-single-20261125/evaluation-p5-pilot-aligned-20261125-iter-000000-pilot",
    "p5-single-20261125/evaluation-p5-pilot-aligned-20261125-iter-008192-pilot",
]

def load(path):
    return json.loads(path.read_text())

contract = load(Path("configs/robot/g1_backpack_control_contract.json"))
scale = np.array([j["action_scale_rad"] for j in contract["joints"]])
offset = np.array([j["nominal_action_offset_rad"] for j in contract["joints"]])
out = {}
for name in roots:
    root = Path("runs") / name
    report = load(root / "report.json")
    env = load(root / "environment.json")
    reload = load(root / "reload.json")
    bias = np.array(env["physical_context"][-29:])
    prior = {"pose": 0, "target": 0, "pelvis": 0, "joints": 0}
    completions = collections.Counter()
    for row in report["episodes"]:
        episode = load(root / "episodes" / (row["clip_id"] + ".json"))
        clip = episode["clip"]
        records = episode["rollout"]["records"]
        start, end = clip["start"], clip["end"]
        indices = np.minimum(np.arange(1, len(records) + 1), clip["frames"] - 1)
        with np.load(clip["path"], allow_pickle=False) as motion:
            qref = np.concatenate([motion["root_pos_w"], motion["root_quat_w"], motion["joint_pos"]], axis=1)[indices]
        assert np.array_equal(indices, [r["scored_reference_local_frame"] for r in records])
        assert [r["reference_before"] for r in records] == list(range(start, start + len(records)))
        assert records[-1]["after_reset_initial_state"] is not None
        assert all(r["after_reset_initial_state"] is None for r in records[:-1])
        for i, r in enumerate(records):
            assert r["reference_goal_window"] == [min(start + i + 5 * j, end - 1) for j in range(10)]
        prior["pose"] = max(prior["pose"], float(np.max(np.abs(
            np.array([r["before_full_state"][:36] for r in records]) -
            np.array([r["before_qpos"] for r in records])))))
        prior["target"] = max(prior["target"], float(np.max(np.abs(
            np.array([r["joint_pos_target"] for r in records]) -
            (offset + scale * np.array([r["raw_action"] for r in records]) - bias)))))
        actual = np.array([r["after_qpos"] for r in records])
        pelvis = np.linalg.norm(actual[:, :3] - qref[:, :3], axis=1).mean()
        joints = np.abs(actual[:, 7:] - qref[:, 7:]).mean()
        prior["pelvis"] = max(prior["pelvis"], abs(pelvis - row["pelvis_mean_m"]))
        prior["joints"] = max(prior["joints"], abs(joints - row["joint_mae_rad"]))
        flags = records[-1]["termination_terms"]
        complete = flags["motion_end"] and sum(flags.values()) == 1 and len(records) == clip["frames"]
        assert complete == row["complete"]
        completions[row["split"]] += complete
    assert max(prior.values()) < 3e-6, (root, prior)
    assert all(d["max_abs_error"] < 1e-6 for d in reload["fixed_outputs"].values())
    out[name] = {"completion": completions, "pilot": report["pilot"], "wall_ratio": report["rollout_realtime_factor"],
                 "max_absolute_differences": prior, "reload_pid": reload["process_id"]}
assert len({record["reload_pid"] for record in out.values()}) == len(roots)
print(json.dumps(out, indent=2))
