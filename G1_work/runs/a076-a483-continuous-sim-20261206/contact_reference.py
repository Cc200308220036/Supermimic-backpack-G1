"""Build one A076–A483–A076 reference with contact-constrained steps."""

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from deploy.run_motion import Reference
from standing_handover_fixed.control import smoothstep
from standing_handover_fixed.observe_robot import NAMES


def blend_rotation(start, end, weight):
    relative = Rotation.from_matrix(end @ np.swapaxes(start, -1, -2)).as_rotvec()
    return Rotation.from_rotvec(weight * relative).as_matrix() @ start


class ContactReference:
    def __init__(self, package, controller, feet, standing, stance_center, source, output,
                 *, first_swing, step_height, swing_time, transfer_time, body_drop,
                 transfer_fraction, settle_second_step=False, right_swing_height=.055):
        self.controller = controller
        self.feet = feet
        self.work = mujoco.MjData(controller.model)
        self.legs = np.array([
            i for i, name in enumerate(NAMES)
            if "_hip_" in name or "_knee_" in name or "_ankle_" in name or name == "waist_roll_joint"
        ])
        self.dt = package.dt
        self.bounds = (
            np.r_[[-np.inf] * 3, package.soft_limits[self.legs, 0], [-.09, -.09]],
            np.r_[[np.inf] * 3, package.soft_limits[self.legs, 1], [.09, .09]],
        )
        with np.load(source, allow_pickle=False) as data:
            np.testing.assert_array_equal(data["joint_names"], NAMES)
            motion = {key: data[key].copy() for key in (
                "joint_pos", "joint_vel", "root_pos_w", "root_quat_w",
                "root_lin_vel_w", "root_ang_vel_w",
            )}
            np.testing.assert_allclose(float(data["fps"]) * self.dt, 1)
        q_raw, dq_raw = motion["joint_pos"], motion["joint_vel"]
        self.clip_frames = len(q_raw)
        raw_rot = Rotation.from_quat(motion["root_quat_w"], scalar_first=True)
        initial_rot = Rotation.from_matrix(standing.rotation)
        heading = initial_rot.as_euler("xyz")[2] - raw_rot[0].as_euler("xyz")[2]
        heading_rot = Rotation.from_rotvec([0, 0, heading])
        raw_rot = heading_rot * raw_rot
        raw_position = heading_rot.apply(motion["root_pos_w"])
        raw_vel = heading_rot.apply(motion["root_lin_vel_w"])
        raw_omega = heading_rot.apply(motion["root_ang_vel_w"])

        # Use the measured A076 stance midpoint for the common horizontal origin.
        stand_pose = np.r_[[0, 0, .78], initial_rot.as_quat(scalar_first=True), standing.q]
        stand_pose = self.align_ground(stand_pose, stance_center)
        raw_pose = np.c_[raw_position, raw_rot.as_quat(scalar_first=True), q_raw]
        raw_pose += self.align_ground(raw_pose[0], stance_center) - raw_pose[0]

        timing = dict(step_height=step_height, swing_time=swing_time,
                      transfer_time=transfer_time, body_drop=body_drop,
                      transfer_fraction=transfer_fraction)
        front, front_stage, front_support = self.transition(
            stand_pose, raw_pose[0], first_swing, settle_second_step=settle_second_step,
            right_swing_height=right_swing_height, **timing
        )
        back, back_stage, back_support = self.transition(
            raw_pose[-1], stand_pose, 1 - first_swing, **timing
        )

        # Match the original endpoint velocities over the eight adjacent samples.
        front = self.match_tangent(front, dq_raw[0], raw_vel[0], raw_omega[0], end=True)
        back = self.match_tangent(back, dq_raw[-1], raw_vel[-1], raw_omega[-1], end=False)
        pause_n = round(.6 / self.dt)
        self.to_frames = pause_n + len(front) - 1
        self.back_start = self.to_frames + self.clip_frames
        self.pose = np.concatenate((np.repeat(stand_pose[None], pause_n, axis=0),
                                    front[:-1], raw_pose, back[1:]))
        self.stage = np.asarray(["A076 起步保持"] * pause_n + front_stage[:-1] +
                                ["A483 原始动作"] * self.clip_frames + back_stage[1:])
        self.support = np.r_[np.full(pause_n, -1), front_support[:-1],
                             np.full(self.clip_frames, -2), back_support[1:]]
        self.confirm_support = {}
        if settle_second_step:
            first_touchdown = np.flatnonzero(self.support[:self.to_frames] == 1 - first_swing)[-1]
            second_liftoff = np.flatnonzero(self.support[:self.to_frames] == first_swing)[0]
            self.confirm_support = {
                int(first_touchdown): ("左脚落地稳定", .18),
                int(second_liftoff-1): ("左脚承重稳定，开始右脚换位", .65),
            }
        self.preview_until = min(self.confirm_support, default=None)
        self.qs = self.pose[:, 7:]
        self.dqs = np.gradient(self.qs, self.dt, axis=0)
        self.rotations = Rotation.from_quat(self.pose[:, 3:7], scalar_first=True).as_matrix()
        velocities = np.gradient(self.pose[:, :3], self.dt, axis=0)
        angular_velocities = np.zeros((len(self.pose), 3))
        rotations = Rotation.from_matrix(self.rotations)
        angular_velocities[1:-1] = (rotations[2:] * rotations[:-2].inv()).as_rotvec() / (2 * self.dt)
        original = slice(self.to_frames, self.back_start)
        self.dqs[original] = dq_raw
        velocities[original] = raw_vel
        angular_velocities[original] = raw_omega
        self.dqs[-1] = 0
        self.frame = 0

        planned_feet, self.com, self.soles = [], [], []
        for pose in self.pose:
            pos, _, com, sole = self.kinematics(pose)
            planned_feet.append(pos)
            self.com.append(com)
            self.soles.append(sole)
        self.planned_feet = np.asarray(planned_feet)
        self.com = np.asarray(self.com)
        self.soles = np.asarray(self.soles)
        assert np.isfinite(self.pose).all() and np.isfinite(self.dqs).all()
        assert np.all(self.qs >= package.soft_limits[:, 0] - 1e-6)
        assert np.all(self.qs <= package.soft_limits[:, 1] + 1e-6)
        np.testing.assert_array_equal(self.qs[original], q_raw)
        np.testing.assert_array_equal(self.dqs[original], dq_raw)
        np.savez_compressed(
            output, joint_names=np.asarray(NAMES), fps=1/self.dt,
            root_pos_w=self.pose[:, :3], root_quat_w=self.pose[:, 3:7],
            root_lin_vel_w=velocities, root_ang_vel_w=angular_velocities,
            joint_pos=self.qs, joint_vel=self.dqs, phase=self.stage, support_side=self.support,
            foot_xyz_w=self.planned_feet, foot_sole_z_m=self.soles, com_xyz_w=self.com,
            a483_frames_zero_based=np.arange(self.to_frames, self.back_start),
            support_confirmation_frames_zero_based=np.asarray(list(self.confirm_support), dtype=int),
        )
        self.reference = Reference(output.parent, {"file": output.name, "frames": len(self.pose)},
                                   package.layout)

    def kinematics(self, pose):
        c, d = self.controller, self.work
        d.qpos[:7], d.qpos[c.qpos] = pose[:7], pose[7:]
        mujoco.mj_kinematics(c.model, d)
        mujoco.mj_comPos(c.model, d)
        sole = [
            min(d.geom_xpos[g, 2] - c.model.geom_size[g, 0]
                - abs(d.geom_xmat[g, 8]) * c.model.geom_size[g, 1] for g in group)
            for group in c.foot_geoms
        ]
        return (d.site_xpos[self.feet].copy(), d.site_xmat[self.feet].reshape(2, 3, 3).copy(),
                d.subtree_com[c.anchor].copy(), sole)

    def align_ground(self, pose, stance_center):
        pos, _, _, sole = self.kinematics(pose)
        aligned = pose.copy()
        aligned[:2] += stance_center - pos[:, :2].mean(axis=0)
        aligned[2] -= min(sole)
        return aligned

    def transition(self, start, end, first_swing, *, step_height, swing_time,
                   transfer_time, body_drop, transfer_fraction, settle_second_step=False,
                   right_swing_height=.055):
        p0, r0, com0, _ = self.kinematics(start)
        p1, r1, com1, _ = self.kinematics(end)
        rot0, rot1 = Rotation.from_quat(np.stack((start[3:7], end[3:7])), scalar_first=True).as_matrix()
        foot_pos, foot_rot = p0.copy(), r0.copy()
        center = com0[:2].copy()
        first_stance = 1 - first_swing
        first_weight = p0[first_stance, :2]
        second_weight = p1[first_swing, :2]
        first_weight = center + transfer_fraction * (first_weight - center)
        after_first_mid = (p1[first_swing, :2] + p0[first_stance, :2]) / 2
        second_fraction = .73 if settle_second_step else transfer_fraction
        second_weight = after_first_mid + second_fraction * (second_weight - after_first_mid)
        second_transfer = 1.28 if settle_second_step else transfer_time
        targets = [
            ("重心转移到" + ("左脚" if first_stance == 0 else "右脚"), transfer_time, first_weight, -1),
            ("左脚换位落脚" if first_swing == 0 else "右脚换位落脚", swing_time, first_weight, first_swing),
            ("重心转移到" + ("左脚" if first_swing == 0 else "右脚"), second_transfer, second_weight, -1),
            ("左脚换位落脚" if first_stance == 0 else "右脚换位落脚", swing_time, second_weight, first_stance),
            ("双脚承重回中", transfer_time, com1[:2], -1),
        ]
        counts = [round(seconds / self.dt) for _, seconds, _, _ in targets]
        elapsed = 0
        poses, stage, support = [start.copy()], [targets[0][0]], [-1]
        prior = np.r_[start[:3], start[7:][self.legs], [0, 0]]
        for stage_index, ((name, _, center_end, swing), count) in enumerate(zip(targets, counts, strict=True)):
            second_swing = settle_second_step and stage_index == 3
            landing_center = center_end.copy()
            if swing >= 0:
                new_midpoint = (p1[swing, :2] + foot_pos[1 - swing, :2]) / 2
                landing_center += (.62 if second_swing else .42) * (new_midpoint - center_end)
            for index in range(1, count+1):
                u = index / count
                weight = smoothstep(u)
                global_weight = smoothstep((elapsed + index) / sum(counts))
                pose = start + global_weight * (end - start)
                quat = Rotation.from_matrix(blend_rotation(rot0, rot1, global_weight))
                pose[3:7] = quat.as_quat(scalar_first=True)
                # Lower the pelvis before the first step and raise it after the second.
                lowering = (weight if elapsed == 0 else
                            1 - weight if elapsed + count == sum(counts) else 1)
                root_z = pose[2] - body_drop * lowering
                target_pos, target_rot = foot_pos.copy(), foot_rot.copy()
                target_com = center + weight * (center_end - center)
                position_weight = np.full((2, 1), 3.0)
                angles_weight = np.full((2, 3), .20)
                if swing >= 0:
                    position_weight[swing] = 1.5
                    travel = smoothstep(np.clip((u-.21)/.60, 0, 1)) if second_swing else weight
                    target_pos[swing] += travel * (p1[swing] - foot_pos[swing])
                    lift = right_swing_height if second_swing else step_height
                    target_pos[swing, 2] += lift * 64 * u**3 * (1 - u)**3
                    target_rot[swing] = blend_rotation(foot_rot[swing], r1[swing], travel)
                    # The airborne foot can roll and pitch to stay within ankle range.
                    level = 1 - smoothstep(min(u, 1-u) / .22)
                    angles_weight[swing, :2] = .015 + .185 * level
                    landing_start = .50 if second_swing else .47
                    target_com += (landing_center - center_end) * smoothstep(
                        np.clip((u-landing_start)/(1-landing_start), 0, 1)
                    )
                nominal_waist_roll = pose[7 + self.legs[-1]]

                def error(x):
                    pose[:3], pose[7 + self.legs] = x[:3], x[3:-2]
                    pose[3:7] = (Rotation.from_rotvec([x[-2], x[-1], 0]) * quat).as_quat(
                        scalar_first=True
                    )
                    pos, rot, com, _ = self.kinematics(pose)
                    angle = Rotation.from_matrix(target_rot @ rot.transpose(0, 2, 1)).as_rotvec()
                    return np.r_[(position_weight * (pos - target_pos)).ravel(),
                                 (angles_weight * angle).ravel(),
                                 com[:2] - target_com, .40 * (x[2] - root_z),
                                 .025 * (x[-3] - nominal_waist_roll), .045 * x[-2:]]

                solution = least_squares(error, prior, bounds=self.bounds, max_nfev=30,
                                         ftol=1e-8, xtol=1e-8, gtol=1e-8)
                residual = error(solution.x)
                position_error = residual[:6].reshape(2, 3) / position_weight
                if np.max(np.abs(position_error)) > .003 or np.max(np.abs(residual[12:14])) > .008:
                    limited = [NAMES[self.legs[i]] for i in np.flatnonzero(solution.active_mask[3:-2])]
                    raise ValueError(f"{name}第 {index} 帧参考求解残差 {residual}，到达关节限位 {limited}")
                poses.append(pose.copy())
                stage.append(name)
                support.append(1 - swing if swing >= 0 else -1)
                prior = solution.x
            if swing >= 0:
                foot_pos[swing], foot_rot[swing] = p1[swing], r1[swing]
            center = landing_center
            elapsed += count
        poses[-1] = end.copy()
        return np.asarray(poses), stage, support

    def match_tangent(self, poses, joint_velocity, root_velocity, root_omega, *, end):
        # The generated transfer has a zero endpoint slope before joining the original.
        for offset in range(1, 9):
            sample = -1 - offset if end else offset
            signed_time = offset * self.dt * (-1 if end else 1)
            factor = signed_time * (1 - smoothstep(offset / 9))
            poses[sample, :3] += factor * root_velocity
            poses[sample, 7:] += factor * joint_velocity
            rot = Rotation.from_quat(poses[sample, 3:7], scalar_first=True)
            poses[sample, 3:7] = (Rotation.from_rotvec(factor * root_omega) * rot).as_quat(scalar_first=True)
        return poses

    @property
    def q(self):
        return self.qs[self.frame]

    @property
    def rotation(self):
        return self.rotations[self.frame]

    def goal(self, frames, base):
        assert frames == len(self.reference.offsets)
        if self.preview_until is None:
            return self.reference.goal(self.frame, base)
        future = self.frame + self.reference.offsets
        indices = np.minimum(future, self.preview_until)
        velocity = self.dqs[indices].copy()
        velocity[future >= self.preview_until] = 0
        relative = (base.T @ self.rotations[indices])[..., :2]
        return np.r_[np.c_[self.qs[indices], velocity].ravel(), relative.ravel()].astype(np.float32)
