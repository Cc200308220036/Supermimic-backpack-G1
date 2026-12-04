"""从训练用的慢走示范与部署站姿生成左右掌向参考。"""

import json
from collections import defaultdict
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent


def main():
    cfg = json.loads((ROOT.parent / "training-design.json").read_text())
    inputs = cfg["inputs"]
    excluded = set(
        json.loads(Path(inputs["existing_exclusions"]).read_text())["excluded_sources"]
    )
    excluded.update(inputs["added_excluded_sources"])
    selection = Path(inputs["natural_selection"])
    model = mujoco.MjModel.from_xml_path(cfg["robot_xml"])
    data = mujoco.MjData(model)
    hands = [model.body(s + "_wrist_yaw_link").id for s in ("left", "right")]
    feet = [model.body(s + "_ankle_roll_link").id for s in ("left", "right")]
    torso = model.body("torso_link").id

    def joint_indices(names):
        return [int(model.jnt_qposadr[model.joint(str(n)).id]) for n in names]

    def measure(pos, q, joints, indices):
        data.qpos[:3], data.qpos[3:7], data.qpos[indices] = pos, q, joints
        mujoco.mj_fwdPosition(model, data)
        inv = data.xquat[torso].copy()
        inv[1:] *= -1
        pair = np.empty((2, 4))
        for i, h in enumerate(hands):
            mujoco.mju_mulQuat(pair[i], inv, data.xquat[h])
        w, x, y, z = q
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        delta = data.xpos[feet[0], :2] - data.xpos[feet[1], :2]
        lead = delta @ [np.cos(yaw), np.sin(yaw)]
        return (1 if lead > 0.03 else 2 if lead < -0.03 else 0), pair

    phases = [defaultdict(list) for _ in range(3)]
    clips = []
    for row in json.loads(selection.read_text())["clips"]:
        source = row["source_id"]
        if row["data_source"] == "LAFAN1":
            source = "lafan1/g1/" + source
        if (
            source in excluded
            or row["phase"] != "持续前行"
            or not 0.25 <= row["forward_m_s"] <= 0.40
        ):
            continue
        clips.append(row["path"])
        with np.load(selection.parent / row["path"]) as d:
            indices = joint_indices(d["joint_names"])
            for pos, q, joints in zip(
                d["root_pos_w"], d["root_quat_w"], d["joint_pos"], strict=True
            ):
                group, hand = measure(pos, q, joints, indices)
                phases[group][source].append(hand)
    with np.load(inputs["standing_pose"]) as d:
        names = d["joint_names"] if "joint_names" in d else json.loads(
            (Path(inputs["motion_file"]) / "joint_names.json").read_text()
        )
        _, standing = measure(
            d["root_pos_w"][0], d["root_quat_w"][0], d["joint_pos"][0], joint_indices(names)
        )
    centers, radii = [], []
    for group in (phases if clips else []):
        samples = np.concatenate(list(group.values()))
        weights = np.concatenate(
            [np.full(len(v), 1 / (len(v) * len(group))) for v in group.values()]
        )
        center_pair, radius_pair = [], []
        for side in range(2):
            q = samples[:, side]
            distance = 2 * np.rad2deg(np.arccos(np.clip(abs(q @ q.T), 0, 1)))
            i = np.argmin(distance @ weights)
            order = np.argsort(distance[i])
            limit = np.searchsorted(np.cumsum(weights[order]), 0.90)
            center_pair.append(q[i].tolist())
            radius_pair.append(float(distance[i, order[limit]]))
        centers.append(center_pair)
        radii.append(radius_pair)
    bank = dict(
        clips=clips,
        order=["齐平", "左脚在前", "右脚在前"] if clips else [],
        center_wxyz=centers,
        radius_deg=radii,
        standing_wxyz=standing.tolist(),
    )
    Path(cfg["palm"]["reference_file"]).write_text(
        json.dumps(bank, ensure_ascii=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
