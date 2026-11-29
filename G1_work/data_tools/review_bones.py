"""Check 50 Hz references on the compiled backpack model and build grouped splits."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import mjlab  # noqa: F401 -- configures EGL on Linux
import mujoco as mj
import numpy as np
import torch
from mjlab.scene import Scene
from mjlab.tasks.tracking.mdp.commands import MotionLoader
from mjlab.utils.forward_kinematics import ForwardKinematics

from training.backpack_task import backpack_env_cfg

from .bones_seed import PROFILE, digest, joint_names, put_json

BAG_GEOM = "robot/backpack_collision"


def build_reference_model(robot_xml):
    cfg = backpack_env_cfg(robot_xml)
    scene = Scene(cfg.scene, device="cpu")
    model = scene.compile()
    cfg.sim.mujoco.apply(model)
    names = joint_names()
    joints = [model.joint("robot/" + name).id for name in names]
    qpos_addresses = model.jnt_qposadr[joints]
    body_ids = [model.body("robot/" + name).id for name in scene["robot"].body_names]
    motion = cfg.commands["motion"]
    tracked_rows = [scene["robot"].body_names.index(name) for name in motion.body_names]
    tracked_ids = np.asarray(body_ids)[tracked_rows]
    feet = [
        g
        for g in range(model.ngeom)
        if model.geom(g).name.startswith(("robot/left_foot", "robot/right_foot"))
        and model.geom_type[g] == mj.mjtGeom.mjGEOM_CAPSULE
    ]
    ground = next(
        g for g in range(model.ngeom) if model.geom_type[g] == mj.mjtGeom.mjGEOM_PLANE
    )
    if len(feet) != 14 or motion.anchor_body_name != "pelvis":
        raise ValueError("Unexpected backpack reference scene contract")
    pelvis = model.body("robot/pelvis").id
    root_joint = model.body_jntadr[pelvis]
    assert model.jnt_type[root_joint] == mj.mjtJoint.mjJNT_FREE
    root_index = int(model.jnt_qposadr[root_joint])
    fk = ForwardKinematics(
        model,
        torch.tensor(body_ids),
        torch.tensor(qpos_addresses),
        torch.tensor(tracked_rows),
        device="cuda:0",
    )
    if fk.joint_names != names:
        raise ValueError("Compiled FK joint order differs from the P2 contract")
    return model, (joints, qpos_addresses, tracked_ids, feet, ground, root_index), fk


def load_reference(path, fk, target_fps):
    motion = MotionLoader(str(path), fk, device="cuda:0")
    if motion.fps != target_fps:
        raise ValueError(f"NPZ has {motion.fps} Hz, expected {target_fps}")
    frames = motion.time_step_total
    for field, width in (
        ("root_pos_w", 3),
        ("root_quat_w", 4),
        ("root_lin_vel_w", 3),
        ("root_ang_vel_w", 3),
        ("joint_pos", 29),
        ("joint_vel", 29),
    ):
        tensor = getattr(motion, field)
        if tensor.shape != (frames, width) or not torch.isfinite(tensor).all():
            raise ValueError(f"Invalid shape or values for {field}")
    if not torch.allclose(
        motion.root_quat_w.norm(dim=-1),
        torch.ones_like(motion.root_quat_w[:, 0]),
        atol=2e-6,
        rtol=0,
    ):
        raise ValueError("NPZ orientations are not unit quaternions")
    return motion


def inspect_clip(path, model, indices, fk, profile, category):
    motion = load_reference(path, fk, profile["target_fps"])
    joints, qadr, track, feet, ground, root_index = indices
    root_slice = slice(root_index, root_index + 7)
    poses = (
        torch.cat((motion.root_pos_w, motion.root_quat_w, motion.joint_pos), dim=-1)
        .cpu()
        .numpy()
    )
    limits = model.jnt_range[joints]
    joint_excess = np.maximum(
        limits[:, 0] - poses[:, 7:], poses[:, 7:] - limits[:, 1]
    ).max()
    endpoints = {0, len(poses) // 2, len(poses) - 1}
    samples = torch.tensor(sorted(endpoints), device=motion.root_pos_w.device)
    gpu_pos, gpu_quat, *_ = motion.body_state(samples)
    gpu_pos, gpu_quat = gpu_pos.cpu().numpy(), gpu_quat.cpu().numpy()
    data = mj.MjData(model)
    box = model.geom(BAG_GEOM).id
    foot_halflen = model.geom_size[feet, 1]
    foot_radius = model.geom_size[feet, 0]
    threshold = profile["kinematic_review"]
    minimum_ground = float("inf")
    unsupported = 0
    max_bag_overlap = 0.0
    bag_geoms = set()
    support_geoms = set()
    max_fk_pos = 0.0
    max_fk_quat = 0.0
    for frame, pose in enumerate(poses):
        data.qpos[root_slice] = pose[:7]
        data.qpos[qadr] = pose[7:]
        mj.mj_forward(model, data)
        plane_normal = data.geom_xmat[ground].reshape(3, 3)[:, 2]
        foot_centers = (data.geom_xpos[feet] - data.geom_xpos[ground]) @ plane_normal
        foot_axes = data.geom_xmat[feet].reshape(-1, 3, 3)[:, :, 2] @ plane_normal
        lowest_feet = float(
            np.min(foot_centers - abs(foot_axes) * foot_halflen - foot_radius)
        )
        minimum_ground = min(minimum_ground, lowest_feet)
        unsupported += lowest_feet > threshold["both_feet_clearance_m"]
        for hit in data.contact:
            a, b = int(hit.geom1), int(hit.geom2)
            depth = max(0.0, -float(hit.dist))
            if box in (a, b) and depth:
                other = model.geom(b if a == box else a).name
                bag_geoms.add(other)
                max_bag_overlap = max(max_bag_overlap, depth)
            if ground in (a, b) and depth:
                other_id = b if a == ground else a
                if other_id not in feet:
                    support_geoms.add(model.geom(other_id).name)
        if frame in endpoints:
            i = sorted(endpoints).index(frame)
            max_fk_pos = max(
                max_fk_pos, float(np.abs(gpu_pos[i] - data.xpos[track]).max())
            )
            quat_difference = np.minimum(
                np.max(abs(gpu_quat[i] - data.xquat[track]), axis=1),
                np.max(abs(gpu_quat[i] + data.xquat[track]), axis=1),
            )
            max_fk_quat = max(max_fk_quat, float(quat_difference.max()))
    if not np.isfinite(minimum_ground) or max_fk_pos > 2e-5 or max_fk_quat > 2e-5:
        raise ValueError(f"Reference FK mismatch: {max_fk_pos}, {max_fk_quat}")
    unsupported_fraction = float(unsupported / len(poses))
    reasons = []
    if minimum_ground < -threshold["maximum_ground_penetration_m"]:
        reasons.append("foot penetrates the ground plane")
    if unsupported_fraction > threshold["maximum_unsupported_fraction"]:
        reasons.append("both feet float above the ground for too many frames")
    if max_bag_overlap > threshold["maximum_backpack_penetration_m"]:
        reasons.append("backpack contact penetration exceeds the threshold")
    if support_geoms:
        reasons.append("non-foot geometry penetrates the ground")
    if joint_excess > threshold["maximum_joint_limit_excess_rad"]:
        reasons.append("joint limit excess")
    w, x, y, z = poses[:, 3:7].T
    yaw = np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    velocity = motion.root_lin_vel_w[:, :2].cpu().numpy()
    vx, vy = velocity.T
    forward = float(np.mean(vx * np.cos(yaw) + vy * np.sin(yaw)))
    sideways = float(np.mean(np.abs(-vx * np.sin(yaw) + vy * np.cos(yaw))))
    travel = float(np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1).sum())
    yaw_span = float(np.ptp(yaw))
    speed = np.linalg.norm(velocity, axis=1)
    window = min(len(speed), round(motion.fps * 0.4))
    window_means = np.convolve(speed, np.ones(window) / window, mode="valid")
    final_speed = float(window_means[-1])
    slowdown = float(window_means.max() - final_speed)
    if category == "forward_walk" and (
        forward < threshold["minimum_forward_speed_m_s"]
        or sideways > max(0.25, 0.7 * forward)
    ):
        reasons.append("root travel is not predominantly forward")
    if category == "stand" and travel > threshold["maximum_standing_travel_m"]:
        reasons.append("too much root travel for a standing clip")
    if category == "turn" and yaw_span < threshold["minimum_turn_yaw_span_rad"]:
        reasons.append("insufficient turning")
    if category == "stop" and (
        final_speed > threshold["maximum_stop_end_speed_m_s"]
        or slowdown < threshold["minimum_stop_slowdown_m_s"]
    ):
        reasons.append("no clear walking-to-stop transition")
    return {
        "status": "rejected" if reasons else "screened",
        "reasons": reasons,
        "frames": len(poses),
        "mean_heading_forward_speed_m_s": forward,
        "mean_absolute_lateral_speed_m_s": sideways,
        "planar_root_travel_m": travel,
        "yaw_span_rad": yaw_span,
        "last_0_4s_planar_speed_m_s": final_speed,
        "peak_to_final_planar_slowdown_m_s": slowdown,
        "min_foot_ground_distance_m": minimum_ground,
        "unsupported_frame_fraction": unsupported_fraction,
        "non_foot_ground_geoms": sorted(support_geoms),
        "deepest_backpack_contact_m": max_bag_overlap,
        "backpack_contact_geoms": sorted(bag_geoms),
        "max_joint_limit_excess_rad": float(max(0, joint_excess)),
        "fk_max_abs_position_error_m": max_fk_pos,
        "fk_max_abs_quaternion_component_error": max_fk_quat,
    }


def preview(path, output, model, indices, fk, profile, *, max_frames=300):
    import imageio_ffmpeg

    motion = load_reference(path, fk, profile["target_fps"])
    _, qadr, _, _, _, root_index = indices
    poses = (
        torch.cat((motion.root_pos_w, motion.root_quat_w, motion.joint_pos), dim=-1)
        .cpu()
        .numpy()
    )
    data = mj.MjData(model)
    camera = mj.MjvCamera()
    camera.distance, camera.azimuth, camera.elevation = 2.6, 138, -8
    width, height = 640, 480
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio_ffmpeg.write_frames(
        str(output), (width, height), fps=25, codec="libx264"
    )
    writer.send(None)
    try:
        with mj.Renderer(model, height=height, width=width) as renderer:
            for pose in poses[:max_frames:2]:
                data.qpos[root_index : root_index + 7] = pose[:7]
                data.qpos[qadr] = pose[7:]
                mj.mj_forward(model, data)
                camera.lookat[:] = (pose[0], pose[1], 0.65)
                renderer.update_scene(data, camera)
                writer.send(np.ascontiguousarray(renderer.render()))
    finally:
        writer.close()


def split_groups(clips):
    eligible = []
    per_category = Counter()
    for row in clips:
        if row["status"] != "screened":
            continue
        category = row["category"]
        if per_category[category] >= 12:
            row["split"] = "reserve"
            continue
        eligible.append(row)
        per_category[category] += 1
    sizes = Counter(row["category"] for row in eligible)
    groups = defaultdict(list)
    for row in eligible:
        groups[row["source_group"]].append(row)
    ordered = sorted(groups, key=lambda g: hashlib.sha256(g.encode()).hexdigest())
    validation_groups = set()
    target = max(1, round(len(eligible) / 5))
    count = 0
    for group in ordered:
        remaining = sizes.copy()
        remaining.subtract(row["category"] for row in groups[group])
        if min(remaining.values()) > 0:
            validation_groups.add(group)
            sizes = remaining
            count += len(groups[group])
        if count >= target:
            break
    train = [
        row["npz"] for row in eligible if row["source_group"] not in validation_groups
    ]
    val = [row["npz"] for row in eligible if row["source_group"] in validation_groups]
    for row in eligible:
        row["split"] = (
            "validation" if row["source_group"] in validation_groups else "train"
        )
    return train, val


def verify_split(paths, root, fk, fps):
    if not paths:
        return {"clips": 0, "frames": 0}
    files = [root / relative for relative in paths]
    loaded = MotionLoader([str(path) for path in files], fk, device="cuda:0")
    if loaded.fps != fps:
        raise ValueError(f"Split MotionLoader FPS mismatch: {loaded.fps}")
    offset = 0
    ends = []
    for path in files:
        with np.load(path, allow_pickle=False) as clip:
            size = len(clip["joint_pos"])
            boundary = [offset, offset + size - 1]
            for field in (
                "root_pos_w",
                "root_quat_w",
                "root_lin_vel_w",
                "root_ang_vel_w",
                "joint_pos",
                "joint_vel",
            ):
                actual = getattr(loaded, field)[boundary].cpu().numpy()
                np.testing.assert_array_equal(actual, clip[field][[0, -1]])
            offset += size
            ends.append(offset)
    if loaded.motion_ends.tolist() != ends:
        raise ValueError("Split MotionLoader lost clip boundaries")
    return {"clips": len(paths), "frames": offset}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("conversion", type=Path)
    parser.add_argument("npz_root", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--robot-xml", type=Path, required=True)
    parser.add_argument(
        "--preview", type=Path, help="Render the first screened clip, up to six seconds"
    )
    parser.add_argument("--write-splits", action="store_true")
    args = parser.parse_args()
    profile = json.loads(PROFILE.read_bytes())
    conversion = json.loads(args.conversion.read_bytes())
    if conversion["revision"] != profile["revision"]:
        parser.error("Conversion manifest revision does not match the profile")
    model, indices, fk = build_reference_model(args.robot_xml)
    rows = []
    preview_path = None
    for row in conversion["clips"]:
        if row["status"] == "converted":
            path = args.npz_root / row["npz"]
            try:
                if digest(path) != row["npz_sha256"]:
                    raise ValueError("NPZ checksum mismatch")
                reviewed = inspect_clip(
                    path, model, indices, fk, profile, row["category"]
                )
            except (OSError, ValueError, RuntimeError) as exc:
                reviewed = {"status": "rejected", "reasons": [str(exc)]}
            row = {**row, **reviewed}
            if row["status"] == "screened" and preview_path is None:
                preview_path = path
        rows.append(row)
    report = {
        "revision": conversion["revision"],
        "review": "kinematic reference; no policy or dynamic support verification",
        "robot_xml_sha256": digest(args.robot_xml),
        "review_tool_sha256": digest(Path(__file__)),
        "thresholds": profile["kinematic_review"],
        "clips": rows,
    }
    if args.write_splits:
        train, val = split_groups(rows)
        report.update(
            train=train,
            validation=val,
            split_verification={
                name: verify_split(paths, args.npz_root, fk, profile["target_fps"])
                for name, paths in (("train", train), ("validation", val))
            },
        )
    put_json(args.report, report)
    if args.preview is not None and preview_path is not None:
        preview(preview_path, args.preview, model, indices, fk, profile)
        print("Kinematic preview:", args.preview)
    print("Kinematic review:", dict(Counter(row["status"] for row in rows)))
    return int(preview_path is None)


if __name__ == "__main__":
    raise SystemExit(main())
