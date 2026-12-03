"""Select grounded velocity-reference windows from the packed backpack motions."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np

from .fs0_calibration import ReferenceGeometry


LOCOMOTION = re.compile(
    r"walk|jog|run|sprint|strafe|sidestep|side_step|backpedal|turn|step|shuffle", re.I
)


def foot_clearance(scene, position, quaternion, joints):
    model, data = scene.model, scene.data
    clearance = np.empty((len(joints), 2))
    for i, (pos, quat, angles) in enumerate(
        zip(position, quaternion, joints, strict=True)
    ):
        data.qpos[:3] = pos
        data.qpos[3:7] = quat
        data.qpos[scene.qadr] = angles
        mujoco.mj_kinematics(model, data)
        normal = data.geom_xmat[scene.ground].reshape(3, 3)[:, 2]
        centers = (data.geom_xpos[scene.feet] - data.geom_xpos[scene.ground]) @ normal
        axes = data.geom_xmat[scene.feet].reshape(-1, 3, 3)[:, :, 2] @ normal
        bottom = centers - abs(axes) * scene.half_length - scene.radius
        clearance[i] = [bottom[side].min() for side in scene.foot_sides]
    return clearance


def spans(mask):
    changes = np.flatnonzero(np.diff(mask, prepend=False, append=False))
    return zip(changes[::2], changes[1::2], strict=True)


def control_windows(valid, feet, frame_count):
    contact = feet < 0.04
    single_support = contact & ~contact[:, ::-1]
    for a, b in spans(valid):
        start, end = int(2 * a), min(int(2 * b), frame_count)
        # Cover long clips with adjacent windows that each fit one command period.
        divisions = (end - start + 249) // 250
        cuts = np.linspace(start, end, divisions + 1, dtype=int)
        for first, last in zip(cuts[:-1], cuts[1:], strict=True):
            if (
                last - first >= 32
                and single_support[(first + 1) // 2 : (last + 1) // 2].any(axis=0).all()
            ):
                yield int(first), int(last)


def heading_velocity(quat, linear):
    w, x, y, z = quat.T
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    c, s = np.cos(yaw), np.sin(yaw)
    vx, vy = linear[:, :2].T
    return c * vx + s * vy, -s * vx + c * vy


def prepare(data, robot, output):
    pack = data / "packed"
    names = json.loads((pack / "joint_names.json").read_text())
    clip_names = json.loads((pack / "motion_names.json").read_text())
    arrays = {
        key: np.load(pack / f"{key}.npy", mmap_mode="r")
        for key in (
            "root_pos_w",
            "root_quat_w",
            "joint_pos",
            "root_lin_vel_w",
            "root_ang_vel_w",
        )
    }
    ends = np.load(pack / "motion_ends.npy")
    scene = ReferenceGeometry(robot, names)
    rows = []
    counts, frames = Counter(), Counter()
    with (data / "motions.jsonl").open() as manifest:
        for line in manifest:
            clip = json.loads(line)
            index = clip["index"]
            begin, end = clip["start"], clip["end"]
            if clip_names[index] != clip["clip_id"] or ends[index] != end:
                raise ValueError(f"Packed clip order differs at {index}")
            if begin != (ends[index - 1] if index else 0):
                raise ValueError(f"Packed clip start differs at {index}")
            if not LOCOMOTION.search(Path(clip["clip_id"]).name):
                continue
            if end - begin < 32:
                continue

            pos, quat, joints, linear, angular = (a[begin:end] for a in arrays.values())
            vx, vy = heading_velocity(quat, linear)
            wz = angular[:, 2]
            moving = (np.hypot(vx, vy) >= 0.12) | (abs(wz) >= 0.25)
            if moving.sum() < 16:
                continue

            # Assess feet every other frame, keeping the selection on the 50 Hz timeline.
            feet = foot_clearance(scene, pos[::2], quat[::2], joints[::2])
            valid = (feet.min(axis=1) > -0.05) & (pos[::2, 2] > 0.49)
            for a, b in spans((feet > 0.04).all(axis=1)):
                if b - a >= 7:
                    valid[a:b] = False
            for start, stop in control_windows(valid, feet, end - begin):
                area = slice(start, stop)
                if moving[area].sum() < 16:
                    continue
                speed = np.hypot(vx[area], vy[area])
                directions = {
                    "forward": vx[area] >= 0.14,
                    "backward": vx[area] <= -0.14,
                    "left": vy[area] >= 0.14,
                    "right": vy[area] <= -0.14,
                    "turn_left": wz[area] >= 0.25,
                    "turn_right": wz[area] <= -0.25,
                }
                n = min(12, len(speed) // 3)
                early, late = speed[:n].mean(), speed[-n:].mean()
                start_stop = {
                    "start": early < 0.12 and speed.max() > 0.25,
                    "stop": late < 0.12 and speed.max() > 0.25,
                }
                group = clip["clip_id"]
                if clip["is_mirror"]:
                    member = Path(group)
                    group = str(member.with_stem(member.stem.removesuffix("_M")))
                rows.append(
                    {"index": index, "start": start, "end": stop, "group": group}
                )
                for name, mask in directions.items():
                    if int(mask.sum()) >= 8:
                        counts[name] += 1
                        frames[name] += int(mask.sum())
                counts.update(name for name, present in start_stop.items() if present)
                frames.update(
                    {
                        name: int((speed < 0.12).sum())
                        for name, present in start_stop.items()
                        if present
                    }
                )
    expected = (
        "forward",
        "backward",
        "left",
        "right",
        "turn_left",
        "turn_right",
        "start",
        "stop",
    )
    if any(counts[name] == 0 for name in expected):
        raise ValueError(f"Incomplete velocity reference coverage: {dict(counts)}")

    output.mkdir(parents=True, exist_ok=True)
    index_file = output / "velocity-reference.jsonl"
    pending = index_file.with_suffix(".pending")
    with pending.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    pending.replace(index_file)
    stats = {
        "windows": len(rows),
        "clips": len({row["index"] for row in rows}),
        "frames": sum(row["end"] - row["start"] for row in rows),
        "windows_by_motion": dict(counts),
        "frames_by_motion": dict(frames),
        "frame_interval": "clip-relative, end exclusive",
    }
    (output / "velocity-reference-stats.json").write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(stats))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("robot", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.data, args.robot, args.output)


if __name__ == "__main__":
    main()
