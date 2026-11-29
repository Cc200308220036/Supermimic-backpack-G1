"""Run the backpack motion Actor in native MuJoCo on the Mac CPU."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np

from deploy.bundle import actor_session, load_scene, read_bundle
from evaluation.evaluate_motion import anomaly_index, summarize
from evaluation.tracking_metrics import angle_between, distribution


def rotation(quat):
    result = np.empty(9)
    mujoco.mju_quat2Mat(result, np.asarray(quat, dtype=np.float64))
    return result.reshape(3, 3)


class Reference:
    def __init__(self, bundle, clip, layout):
        with np.load(bundle / clip["file"], allow_pickle=False) as motion:
            self.pose = np.concatenate([motion[key] for key in ("root_pos_w", "root_quat_w", "joint_pos")], axis=1)
            self.rotations = np.array([rotation(q) for q in motion["root_quat_w"]])
            self.joints = np.concatenate([motion["joint_pos"], motion["joint_vel"]], axis=1)
            self.root_velocity = np.concatenate([motion["root_lin_vel_w"][0],
                                                 self.rotations[0].T @ motion["root_ang_vel_w"][0]])
        if len(self.pose) != clip["frames"] or not np.isfinite(self.pose).all():
            raise ValueError(f"Invalid reference: {clip['file']}")
        self.offsets = np.arange(layout["goal_reference_frames"]) * layout["goal_reference_stride"]

    def goal(self, frame, base_rotation):
        indices = np.minimum(frame + self.offsets, len(self.pose) - 1)
        relative = (base_rotation.T @ self.rotations[indices])[..., :2]
        return np.concatenate([self.joints[indices].ravel(), relative.ravel()]).astype(np.float32)


class MotionController:
    def __init__(self, bundle, config, model, session):
        self.bundle, self.config, self.model, self.session = bundle, config, model, session
        self.layout = config["layout"]
        rows = config["control"]["joints"]
        self.qpos = np.array([j["qpos_index"] for j in rows])
        self.qvel = np.array([j["qvel_index"] for j in rows])
        self.ctrl = np.array([j["actuator_ctrl_index"] for j in rows])
        self.offset = np.array(self.layout["action_offset"], dtype=np.float32)
        self.scale = np.array(self.layout["action_scale"], dtype=np.float32)
        self.bias = np.array(config["encoder_bias_rad"], dtype=np.float32)
        self.default_pos = np.array(config["default_joint_position_rad"])
        self.default_vel = np.array(config["default_joint_velocity_rad_s"])
        self.soft_limits = np.array([j["soft_joint_limit_rad"] for j in rows])
        self.joint_limits = np.array([j["joint_limit_rad"] for j in rows])
        self.torque_limits = np.array([j["torque_limit_nm"] for j in rows])
        self.anchor = model.body(f'robot/{self.layout["anchor"]}').id
        self.gyro = model.sensor("robot/imu_ang_vel").id
        self.feet = [model.body(f"robot/{side}_ankle_roll_link").id for side in ("left", "right")]
        self.geoms = [model.geom(i).name for i in range(model.ngeom)]
        self.foot_geoms = [{i for i, name in enumerate(self.geoms) if name.startswith(f"robot/{side}_foot")}
                           for side in ("left", "right")]
        self.ground_geoms = set(np.flatnonzero(model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE))
        self.bag = model.geom("robot/backpack_collision").id

    def sensor(self, data, base_rotation, previous_action):
        return np.concatenate([-base_rotation[2], data.sensor(self.gyro).data,
                               data.qpos[self.qpos] + self.bias - self.default_pos,
                               data.qvel[self.qvel] - self.default_vel, previous_action]).astype(np.float32)

    def reset(self, reference):
        data = mujoco.MjData(self.model)
        data.qpos[:7] = reference.pose[0, :7]
        data.qpos[self.qpos] = np.clip(reference.joints[0, :29], *self.soft_limits.T)
        data.qvel[:6] = reference.root_velocity
        data.qvel[self.qvel] = reference.joints[0, 29:]
        mujoco.mj_forward(self.model, data)
        return data

    def action(self, history, goal):
        return self.session.run(["actions"], {"history": history[None], "goal": goal[None]})[0][0]

    def check_warp_inputs(self, reference):
        with (np.load(self.bundle / "parity/actor_io.npz", allow_pickle=False) as actor,
              np.load(self.bundle / "parity/warp_pilot.npz", allow_pickle=False) as warp):
            data = self.reset(reference)
            np.testing.assert_allclose(data.qpos, warp["before_qpos"][0], atol=3e-6, rtol=0)
            previous = np.zeros(29, dtype=np.float32)
            np.testing.assert_allclose(self.sensor(data, rotation(data.qpos[3:7]), previous),
                                       actor["history"][0, -1], atol=3e-6, rtol=0)
            sensor_error, goal_error = [], []
            # Offline comparison of the NumPy/CPU observation code on recorded GPU states.
            for index, frame in enumerate(actor["step"]):
                state = warp["before_state"][frame]
                data.qpos[:] = warp["before_qpos"][frame]
                base_rotation = rotation(data.qpos[3:7])
                data.qvel[:3] = state[36:39]
                data.qvel[3:6] = base_rotation.T @ state[39:42]
                data.qvel[self.qvel] = state[42:]
                mujoco.mj_forward(self.model, data)
                previous = warp["actions"][frame - 1] if frame else np.zeros(29)
                sensor_error.append(np.abs(self.sensor(data, base_rotation, previous) - actor["history"][index, -1]))
                goal_error.append(np.abs(reference.goal(frame, base_rotation) - actor["goal"][index]))
            result = {"samples": len(sensor_error), "sensor_max_abs": float(np.max(sensor_error)),
                      "goal_max_abs": float(np.max(goal_error))}
            if max(result["sensor_max_abs"], result["goal_max_abs"]) > 3e-5:
                raise ValueError(f"CPU observation builders differ from the Warp records: {result}")
            return result

    def episode(self, reference, clip, *, on_state=None):
        data = self.reset(reference)
        protocol = self.config["protocol"]
        terms = self.config["termination"]
        dt = self.layout["policy_dt_s"]
        decimation = self.layout["decimation"]
        timeout_steps = round(protocol["episode_limit_s"] / dt)
        threshold = protocol["torque_saturation_fraction_of_limit"]
        action = np.zeros(29, dtype=np.float32)
        sensor = self.sensor(data, rotation(data.qpos[3:7]), action)
        history = np.repeat(sensor[None], self.layout["history_length"], axis=0)
        poses = [data.qpos.copy()]
        inference_ns, control_ns = [], []
        pos_error, horizontal_error, joint_error, angle_error, torque = [], [], [], [], []
        contact_steps, bag_steps = np.zeros(2, dtype=int), 0
        slide = [[], []]
        previous_contact = np.zeros(2, dtype=bool)
        previous_feet = data.xpos[self.feet, :2].copy()
        min_contact = None
        flags = {}
        if on_state is not None:
            on_state(data, 0, 0, None, {})
        for frame in range(min(clip["frames"], timeout_steps)):
            start = perf_counter()
            goal = reference.goal(frame, rotation(data.qpos[3:7]))
            before_inference = perf_counter()
            action = self.action(history, goal)
            inference_ns.append((perf_counter() - before_inference) * 1e9)
            if not np.isfinite(action).all():
                raise ValueError(f"Actor produced non-finite action at {clip['clip_id']}:{frame}")
            data.ctrl[self.ctrl] = self.offset + self.scale * action - self.bias
            for _ in range(decimation):
                mujoco.mj_step(self.model, data)
            # mj_step leaves kinematics at the start of the final substep.
            # The Warp manager evaluates termination at this stage, before advancing the reference.
            current_anchor = data.xmat[self.anchor].reshape(3, 3)
            flags = {
                "time_out": frame + 1 >= timeout_steps,
                "motion_end": frame + 1 == clip["frames"],
                "anchor_pos": abs(data.xpos[self.anchor, 2] - reference.pose[frame, 2]) > terms["anchor_pos"],
                "anchor_ori": abs(current_anchor[2, 2] - reference.rotations[frame, 2, 2]) > terms["anchor_ori"],
            }
            mujoco.mj_forward(self.model, data)
            if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
                raise ValueError(f"Non-finite physical state at {clip['clip_id']}:{frame}")
            base_rotation = rotation(data.qpos[3:7])
            history[:-1] = history[1:]
            history[-1] = self.sensor(data, base_rotation, action)
            control_ns.append((perf_counter() - start) * 1e9)
            target_frame = min(frame + 1, clip["frames"] - 1)
            target = reference.pose[target_frame]
            if on_state is not None:
                on_state(data, frame + 1, target_frame, action, flags)
            poses.append(data.qpos.copy())
            pos_error.append(np.linalg.norm(data.qpos[:3] - target[:3]))
            horizontal_error.append(np.linalg.norm(data.qpos[:2] - target[:2]))
            joint_error.append(np.abs(data.qpos[self.qpos] - target[7:]))
            angle_error.append(angle_between(base_rotation, reference.rotations[target_frame]))
            torque.append(data.actuator_force[self.ctrl].copy())
            ground_contact, backpack_contact = np.zeros(2, dtype=bool), False
            for hit in data.contact:
                pair = set(hit.geom)
                backpack_contact |= self.bag in pair
                if pair & self.ground_geoms:
                    for side, indices in enumerate(self.foot_geoms):
                        if pair & indices:
                            ground_contact[side] = True
                            min_contact = float(hit.dist) if min_contact is None else min(min_contact, float(hit.dist))
            current_feet = data.xpos[self.feet, :2].copy()
            for side in np.flatnonzero(ground_contact & previous_contact):
                slide[side].append(np.linalg.norm(current_feet[side] - previous_feet[side]) / dt)
            previous_feet, previous_contact = current_feet, ground_contact
            contact_steps += ground_contact
            bag_steps += backpack_contact
            if any(flags.values()):
                break
        poses = np.array(poses)
        torques = np.array(torque)
        joint_poses = poses[1:, self.qpos]
        saturated = (torques <= threshold * self.torque_limits[:, 0]) | (torques >= threshold * self.torque_limits[:, 1])
        result = {key: clip[key] for key in ("clip_id", "split", "category", "frames")}
        result.update(steps=len(pos_error), seconds=len(pos_error) * dt, last_reference_frame=frame,
                      protocol=protocol["protocol"], seed=protocol["seed"],
                      complete=bool(flags["motion_end"] and sum(flags.values()) == 1),
                      termination=",".join(key for key, flag in flags.items() if flag),
                      termination_terms={key: bool(flag) for key, flag in flags.items()},
                      pelvis_mean_m=float(np.mean(pos_error)), pelvis_p95_m=float(np.quantile(pos_error, .95)),
                      pelvis_horizontal_mean_m=float(np.mean(horizontal_error)),
                      pelvis_horizontal_final_m=float(horizontal_error[-1]),
                      joint_mae_rad=float(np.mean(joint_error)), joint_p95_rad=float(np.quantile(joint_error, .95)),
                      pelvis_orientation_rad=distribution(angle_error), foot_ground_contact_steps=contact_steps.tolist(),
                      foot_horizontal_slide_m_s=[distribution(values) for values in slide],
                      min_foot_contact_distance_m=min_contact, backpack_contact_steps=bag_steps,
                      max_joint_saturation_fraction=float(saturated.mean(axis=0).max()),
                      max_joint_limit_excess_rad=float(max(0, (self.joint_limits[:, 0] - joint_poses).max(),
                                                         (joint_poses - self.joint_limits[:, 1]).max())),
                      control_ms=_milliseconds(control_ns), inference_ms=_milliseconds(inference_ns),
                      control_deadline_misses=int(np.count_nonzero(np.asarray(control_ns) > dt * 1e9)))
        return result, poses


def _milliseconds(nanoseconds):
    ms = np.asarray(nanoseconds) / 1e6
    return {**distribution(ms), "max": float(ms.max())}


def _save(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--scope", default="pilot", help="pilot, full, regression, or a clip ID")
    parser.add_argument("--video", action="store_true", help="Record the pilot and the first incomplete clip on macOS")
    args = parser.parse_args()
    bundle = args.bundle.resolve(strict=True)
    config, manifest = read_bundle(bundle)
    scope = args.scope
    if scope == "regression":
        if "regression" not in config:
            parser.error("This bundle has no independent regression suite")
        regression = config["regression"]
        by_id = {clip["clip_id"]: clip for clip in config["motions"]}
        config = {**config, "protocol": regression["protocol"],
                  "motions": [by_id[name] for name in regression["clip_ids"]]}
        scope = "full"
    model = load_scene(bundle, config)
    controller = MotionController(bundle, config, model, actor_session(bundle))
    protocol = config["protocol"]
    pilot = next(clip for clip in config["motions"] if clip["clip_id"] == protocol["first_walk"])
    selected = config["motions"] if scope == "full" else [
        clip for clip in config["motions"] if clip["clip_id"] == (pilot["clip_id"] if scope == "pilot" else scope)]
    if not selected:
        parser.error("Unknown motion clip")
    parity = controller.check_warp_inputs(Reference(bundle, pilot, config["layout"]))
    args.output.mkdir(parents=True)
    (args.output / "episodes").mkdir()
    rows, recordings, warp_comparison = [], {}, None
    for clip in selected:
        reference = Reference(bundle, clip, config["layout"])
        row, poses = controller.episode(reference, clip)
        name = row["clip_id"]
        _save(args.output / "episodes" / f"{name}.json", row)
        rows.append(row)
        is_pilot = name == pilot["clip_id"]
        if is_pilot or len(selected) == 1 or not row["complete"]:
            np.savez_compressed(args.output / "episodes" / f"{name}.npz", poses=poses, reference=reference.pose)
        if is_pilot:
            with np.load(bundle / "parity/warp_pilot.npz", allow_pickle=False) as warp:
                server = np.concatenate([warp["before_qpos"][:1], warp["after_qpos"]])
                shared = min(len(poses), len(server))
                differences = np.linalg.norm(poses[:shared, :3] - server[:shared, :3], axis=1)
                landmarks = sorted({step for step in (0, 1, 25, 50, 100, 200, 300, shared - 1) if step < shared})
                warp_comparison = [{"step": step, "seconds": step * config["layout"]["policy_dt_s"],
                                    "pelvis_distance_m": float(differences[step])} for step in landmarks]
        if args.video and (len(rows) == 1 or (not row["complete"] and len(recordings) == 1)):
            recordings[name] = poses, reference.pose
        print(name, row["steps"], row["termination"], row["pelvis_mean_m"], row["joint_mae_rad"], flush=True)
    report = summarize(rows, protocol)
    report.update(engine="native MuJoCo", provider="ONNX Runtime CPU", schema=manifest["schema"],
                  checkpoint=manifest["checkpoint"], actor_sha256=manifest["actor_sha256"], input_parity=parity,
                  warp_pilot_comparison=warp_comparison,
                  control_deadline_misses=sum(row["control_deadline_misses"] for row in rows),
                  worst_episode_control_p95_ms=max(row["control_ms"]["p95"] for row in rows))
    _save(args.output / "report.json", report)
    _save(args.output / "anomalies.json", anomaly_index(rows, protocol))
    with (args.output / "episodes.csv").open("w", newline="") as stream:
        fields = [key for key, value in rows[0].items() if not isinstance(value, (dict, list))]
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    if args.video:
        from deploy.record_motion import record

        videos = {name: record(args.output / f"{name}.mp4", model, poses, reference, protocol["video_fps"],
                               config["layout"]["policy_dt_s"])
                  for name, (poses, reference) in recordings.items()}
        _save(args.output / "videos.json", videos)


if __name__ == "__main__":
    main()
