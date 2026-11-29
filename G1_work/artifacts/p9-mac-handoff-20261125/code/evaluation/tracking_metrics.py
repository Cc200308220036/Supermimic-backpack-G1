"""Measure closed-loop G1 states against timestamp-aligned reference poses."""

from collections import Counter
import math
from pathlib import Path

import mujoco
import numpy as np

def distribution(values):
    values = np.asarray(values)
    return {"mean": float(values.mean()), "p95": float(np.quantile(values, 0.95))} if values.size else None


def angle_between(rotation, target):
    trace = (rotation * target).sum(axis=(-2, -1))
    return np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0))


def pelvis_pitch(qpos):
    w, x, y, z = qpos[3:7]
    return math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))


def reference_poses(clip):
    with np.load(clip["path"], allow_pickle=False) as data:
        return np.concatenate([data[key] for key in ("root_pos_w", "root_quat_w", "joint_pos")], axis=1)


def track_metrics(episode, clip, model, layout, joints, saturation_fraction):
    records = episode["records"]
    advance = np.array([min(row["reference_before"] + 1, clip["end"] - 1) - clip["start"] for row in records])
    assert np.all((advance >= 0) & (advance < clip["frames"]))
    targets = reference_poses(clip)[advance]
    qpos = np.array([row["after_qpos"] for row in records])
    torque = np.array([row["joint_torque"] for row in records])
    per_joint_error = np.abs(qpos[:, 7:] - targets[:, 7:])
    joint_limits = np.array([j["joint_limit_rad"] for j in joints])
    joint_excess = np.maximum(joint_limits[:, 0] - qpos[:, 7:], qpos[:, 7:] - joint_limits[:, 1])
    torque_limits = np.array([j["torque_limit_nm"] for j in joints])
    saturated = (torque <= saturation_fraction * torque_limits[:, 0]) | (
        torque >= saturation_fraction * torque_limits[:, 1]
    )
    position_delta = qpos[:, :3] - targets[:, :3]
    pos_error = np.linalg.norm(position_delta, axis=1)
    horizontal_error = np.linalg.norm(position_delta[:, :2], axis=1)
    height_error = np.abs(qpos[:, 2] - targets[:, 2])
    pitch_actual = np.array([pelvis_pitch(q) for q in qpos])
    pitch_delta = pitch_actual - np.array([pelvis_pitch(q) for q in targets])
    pitch_error = np.abs(np.arctan2(np.sin(pitch_delta), np.cos(pitch_delta)))
    dot = np.abs(np.einsum("ij,ij->i", qpos[:, 3:7], targets[:, 3:7]))
    orientation_error = 2 * np.arccos(np.clip(dot, 0.0, 1.0))

    names = layout["tracked_bodies"]
    tracked = [model.body(f"robot/{name}").id for name in names]
    anchor = model.body(f'robot/{layout["anchor"]}').id
    feet = {side: model.body(f"robot/{side}_ankle_roll_link").id for side in ("left", "right")}
    actual, reference = mujoco.MjData(model), mujoco.MjData(model)
    body_positions, body_angles = [], []
    contact_counts = Counter()
    slip = {side: [] for side in feet}
    bag = Counter()
    foot_contact_distances = []
    previous_positions, previous_contact = {}, set()
    terrain = {
        model.geom(i).name for i in range(model.ngeom) if model.geom_type[i] == mujoco.mjtGeom.mjGEOM_PLANE
    }

    for index, (pose, goal, row) in enumerate(zip(qpos, targets, records, strict=True)):
        for data, q in ((actual, pose), (reference, goal)):
            data.qpos[:] = q
            mujoco.mj_kinematics(model, data)
        transforms = []
        for data in (actual, reference):
            rotation = data.xmat[anchor].reshape(3, 3)
            body_pos_b = (data.xpos[tracked] - data.xpos[anchor]) @ rotation
            body_rot_b = rotation.T @ data.xmat[tracked].reshape(-1, 3, 3)
            transforms.append((body_pos_b, body_rot_b))
        a, r = transforms
        body_positions.append(np.linalg.norm(a[0] - r[0], axis=-1))
        body_angles.append(angle_between(a[1], r[1]))
        active_feet = set()
        for pair in row["foot_contacts"]:
            partners = pair["geoms"]
            if terrain.intersection(partners):
                active_feet.update(side for side in feet if any(name.startswith(f"robot/{side}_foot") for name in partners))
                foot_contact_distances.append(pair["dist_m"])
        for side in active_feet:
            contact_counts[side] += 1
            if side in previous_contact:
                speed = np.linalg.norm(actual.xpos[feet[side], :2] - previous_positions[side])
                slip[side].append(float(speed / layout["policy_dt_s"]))
        previous_positions = {side: actual.xpos[body, :2].copy() for side, body in feet.items()}
        previous_contact = active_feet
        bag.update(set(name for pair in row["backpack_contacts"]
                       for name in pair["geoms"] if name != "robot/backpack_collision"))
        row["scored_reference_local_frame"] = int(advance[index])
        row["pelvis_position_error_m"] = float(pos_error[index])
        row["pelvis_horizontal_delta_xy_m"] = position_delta[index, :2].tolist()
        row["pelvis_horizontal_error_m"] = float(horizontal_error[index])
        row["pelvis_height_error_m"] = float(height_error[index])
        row["pelvis_pitch_error_rad"] = float(pitch_error[index])
        row["pelvis_orientation_error_rad"] = float(orientation_error[index])
        row["joint_mae_rad"] = float(per_joint_error[index].mean())
        row["tracked_body_position_error_m"] = body_positions[-1].tolist()
        row["tracked_body_orientation_error_rad"] = body_angles[-1].tolist()
        row["joint_torque_saturated"] = saturated[index].tolist()
        row["foot_ground_contact_sides"] = sorted(active_feet)
    body_positions, body_angles = np.asarray(body_positions), np.asarray(body_angles)
    thirds = np.array_split(np.arange(clip["frames"]), 3)
    segments = {}
    scored_controls = np.array([row["reference_before"] - clip["start"] for row in records])
    for name, frames in zip(("early", "middle", "late"), thirds, strict=True):
        scored = np.isin(scored_controls, frames)
        segments[name] = {
            "reference_controls": len(frames), "executed_controls": int(scored.sum()),
            "pelvis_position_error_m": distribution(pos_error[scored]),
            "pelvis_horizontal_error_m": distribution(horizontal_error[scored]),
            "joint_absolute_error_rad": distribution(per_joint_error[scored]),
        }
    return {
        "pelvis_position_error_m": distribution(pos_error),
        "pelvis_horizontal_error_m": distribution(horizontal_error),
        "pelvis_horizontal_final_m": float(horizontal_error[-1]),
        "reference_thirds": segments,
        "pelvis_height_error_m": distribution(height_error),
        "pelvis_pitch_rad": distribution(pitch_actual),
        "pelvis_pitch_error_rad": distribution(pitch_error),
        "pelvis_orientation_error_rad": distribution(orientation_error),
        "joint_absolute_error_rad": distribution(per_joint_error),
        "body_position_error_m_pelvis_frame": distribution(body_positions),
        "body_orientation_error_rad_pelvis_frame": distribution(body_angles),
        "tracked_bodies": {
            name: {"position_m": distribution(body_positions[:, i]),
                   "orientation_rad": distribution(body_angles[:, i])}
            for i, name in enumerate(names)
        },
        "joints": {
            joint["joint_name"]: {
                "absolute_error_rad": distribution(per_joint_error[:, i]),
                "absolute_torque_nm": distribution(np.abs(torque[:, i])),
                "peak_absolute_torque_nm": float(np.abs(torque[:, i]).max()),
                "saturation_fraction": float(saturated[:, i].mean()),
            } for i, joint in enumerate(joints)
        },
        "foot_ground_contact_steps": {side: contact_counts[side] for side in feet},
        "min_foot_contact_distance_m": min(foot_contact_distances, default=None),
        "foot_horizontal_slide_m_s": {side: distribution(slip[side]) for side in feet},
        "max_joint_limit_excess_rad": float(max(0, joint_excess.max())),
        "backpack_contact_steps": sum(bool(row["backpack_contacts"]) for row in records),
        "backpack_contact_seconds_by_geometry": {k: v * layout["policy_dt_s"] for k, v in bag.items()},
    }


def render_episode(path: Path, model, clip, rows, fps):
    import imageio_ffmpeg
    from PIL import Image, ImageDraw

    reference = reference_poses(clip)
    camera = mujoco.MjvCamera()
    center = (reference[:, :2].min(axis=0) + reference[:, :2].max(axis=0)) / 2
    camera.lookat[:] = (*center, 0.65)
    camera.distance = max(2.8, 1.5 + 1.17 * float(np.ptp(reference[:, :2], axis=0).max()))
    camera.azimuth, camera.elevation = 135, -11
    width, height = 560, 416
    states = mujoco.MjData(model), mujoco.MjData(model)
    stride = int(50 / fps)
    assert stride * fps == 50
    writer = imageio_ffmpeg.write_frames(str(path), (width * 2, height), fps=fps, codec="libx264")
    writer.send(None)
    try:
        with mujoco.Renderer(model, height=height, width=width) as renderer:
            # At 25 FPS the first post-step sample is 0.04 s.
            frames = [(rows[0]["before_qpos"], reference[0], 0.0)] + [
                (row["after_qpos"], reference[row["scored_reference_local_frame"]], row["time_s"])
                for row in rows[stride - 1::stride]
            ]
            if frames[-1][2] != rows[-1]["time_s"]:
                row = rows[-1]
                frames.append((row["after_qpos"], reference[row["scored_reference_local_frame"]], row["time_s"]))
            for physical, target, seconds in frames:
                frame = Image.new("RGB", (2 * width, height))
                for i, (state, pose) in enumerate(zip(states, (physical, target), strict=True)):
                    state.qpos[:] = pose
                    mujoco.mj_forward(model, state)
                    renderer.update_scene(state, camera)
                    frame.paste(Image.fromarray(renderer.render()), (i * width, 0))
                draw = ImageDraw.Draw(frame)
                draw.rectangle((0, 0, 2 * width, 30), fill="#151a21")
                draw.text((12, 9), f"Actor / physical     {seconds:.2f} s", fill="white")
                draw.text((width + 12, 9), f"Reference     {clip['clip_id']}", fill="white")
                writer.send(np.asarray(frame))
    finally:
        writer.close()
    return {"fps": fps, "frames": len(frames), "size_px": [width * 2, height],
            "time_basis": "physical simulation time, including initial and terminal state",
            "camera": {"lookat": camera.lookat.tolist(), "distance": camera.distance,
                       "azimuth": camera.azimuth, "elevation": camera.elevation}}
