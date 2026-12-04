"""在手靠近髋腿时局部调整参考肘肩，并复测闭环轨迹。"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from prepare_slow_walk import (
    DT,
    Geometry,
    Simulation,
    cfg,
    measure,
    pack_dataset,
    poses_of,
    write_candidate,
)


MARGIN = 0.010
SEARCH_MARGIN = 0.012
EDITS = np.array(
    [
        (0, 0),
        (1, 0),
        (2, 0),
        (3, 0),
        (4, 0),
        (5, 0),
        (6, 0),
        (7, 0),
        (8, 0),
        (4, 2),
        (6, 2),
        (8, 2),
        (6, 4),
        (8, 4),
        (8, 6),
    ],
    dtype=float,
)


def hand_distance(geo, hand):
    return min(
        mujoco.mj_geomDistance(geo.model, geo.data, hand, leg, 0.04, None)
        for leg in geo.hip_leg
    )


def place(geo, pose):
    geo.data.qpos[:7] = pose[:7]
    geo.data.qpos[geo.qpos] = pose[7:]
    mujoco.mj_kinematics(geo.model, geo.data)


def edit_arms(geo, ref, names):
    poses = poses_of(ref).astype(float)
    indices = np.array(
        [
            [names.index(f"{s}_{j}_joint") for j in ("elbow", "shoulder_roll")]
            for s in ("left", "right")
        ]
    )
    signs = np.array([[-1, 1], [-1, -1]])
    wanted = np.zeros((len(poses), 2, 2))
    original = np.zeros((len(poses), 2))
    for tick, pose in enumerate(poses):
        place(geo, pose)
        for side, hand in enumerate(geo.hands):
            gap = hand_distance(geo, hand)
            original[tick, side] = gap
            if gap >= SEARCH_MARGIN:
                continue
            joints = indices[side]
            proposal = pose.copy()
            for candidate in EDITS[1:]:
                proposal[7 + joints] = np.clip(
                    pose[7 + joints] + np.deg2rad(candidate * signs[side]),
                    *geo.limits[joints].T,
                )
                place(geo, proposal)
                if hand_distance(geo, hand) >= SEARCH_MARGIN:
                    wanted[tick, side] = candidate
                    break
            else:
                raise ValueError(f"手部修正超出角度范围，帧 {tick}，侧 {side}")
            place(geo, pose)

    # 对所需修正量建立前后缓冲，再平滑进入和退出。
    envelope = gaussian_filter1d(
        maximum_filter1d(wanted, size=9, axis=0), sigma=2, axis=0, truncate=2
    )
    for side in range(2):
        joints = indices[side]
        poses[:, 7 + joints] = np.clip(
            poses[:, 7 + joints] + np.deg2rad(envelope[:, side] * signs[side]),
            *geo.limits[joints].T,
        )

    updated = ref.copy()
    updated["joint_pos"] = ref["joint_pos"].copy()
    updated["joint_vel"] = ref["joint_vel"].copy()
    modified = indices.ravel()
    updated["joint_pos"][:, modified] = poses[:, 7 + modified]
    moved = modified[
        np.any(
            updated["joint_pos"][:, modified] != ref["joint_pos"][:, modified], axis=0
        )
    ]
    updated["joint_vel"][:, moved] += np.gradient(
        updated["joint_pos"][:, moved] - ref["joint_pos"][:, moved], DT, axis=0
    )
    return updated, dict(
        original_reference_gap_mm=(1000 * original.min(0)).tolist(),
        changed_frames=int(np.any(envelope > 0, axis=(1, 2)).sum()),
        largest_arm_change_deg=np.rad2deg(
            np.abs(updated["joint_pos"] - ref["joint_pos"]).max(axis=0)
        )[modified].tolist(),
    )


def main(original, output):
    if output.exists():
        raise FileExistsError(output)
    manifest = json.loads((original / "selection.json").read_text())
    report = json.loads((original / "metrics.json").read_text())
    by_clip = {row["clip_id"]: row for row in report["runs"]}
    torch.set_num_threads(1)
    sim = Simulation(Path(cfg["initialize_from"]))
    geo = Geometry(sim.names)
    report.update(
        source_dataset=str(original.resolve()),
        reference_clearance_target_mm=1000 * MARGIN,
    )
    with TemporaryDirectory(dir=output.parent) as folder:
        stage = Path(folder)
        for entry in manifest["clips"]:
            key = entry["clip_id"]
            with np.load(original / entry["path"]) as file:
                ref = {k: file[k] for k in file.files if k != "source_time_s"}
                source_t = file["source_time_s"]
            updated, changes = edit_arms(geo, ref, sim.names)
            trace = sim.track(updated)
            row = by_clip[key]
            if entry["variant"] == "transition":
                lo = entry["teacher_phases"][0]["frames"][0]
                hi = entry["teacher_phases"][1]["frames"][1]
                boundaries = (source_t[lo], source_t[hi])
            else:
                boundaries = (2, 11)
            result = measure(geo, updated, trace, source_t, boundaries=boundaries)
            if (
                not result["completed"]
                or not result["within_joint_limits"]
                or min(result["reference_hand_gap_mm"]) < 1000 * MARGIN
            ):
                raise ValueError(f"参考间距、关节范围或跟踪复核未通过 {key} {result}")
            row["metrics"].update(result | changes)
            write_candidate(stage, row, updated, trace, source_t)
            print(
                key,
                "参考间距",
                result["reference_hand_gap_mm"],
                "跟踪间距",
                result["tracked_hand_gap_mm"],
                "修正帧",
                changes["changed_frames"],
                flush=True,
            )
        packed = stage / "dataset"
        pack_dataset(stage, packed, report, report["runs"])
        packed.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.source, args.output)
