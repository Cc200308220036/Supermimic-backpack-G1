"""第一阶段短程训练使用的并行环境。"""

import json
import math
from pathlib import Path

from mjlab.managers.event_manager import recompute_groups
from mjlab.utils.lab_api.math import matrix_from_quat, quat_from_euler_xyz, quat_mul
from tensordict import TensorDict
import numpy as np
import torch
import torch.nn.functional as F
import yaml

from .latent_decoder_action import ROOT, LatentDecoderAction, joint_rows
from .arm_trajectory import ArmTrajectory
from .ref_anchor import RefAnchor
from .reference_pose import ReferencePose
from .rewards import (
    calm_stand_bonus,
    calm_stand_cost,
    height_reward,
    placement_cost,
    ref_anchor_reward,
    reward,
    support_cost,
)
from .task_state import (
    DEEP_BUTTON_Z_M,
    Stage,
    TaskState,
    below_fall_height,
    episode_end,
)
from .wall_button_scene import WallButtonScene, TRIGGER, distal_sign, hand_path_point

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def horizontal(v, yaw):
    """世界向量转入只随偏航旋转的骨盆系。"""
    x, y, z = v.unbind(-1)
    c, s = yaw.cos(), yaw.sin()
    return torch.stack((c * x + s * y, -s * x + c * y, z), -1)


class ButtonEnv:
    def __init__(self, n, cfg, device, mixed_starts=False):
        self.n, self.device = n, device
        self.scene = s = WallButtonScene(n, device)
        s.stand()
        d = s.data
        self.start_pose = d.qpos[0].clone()
        self.stand_joints = self.start_pose[s.pos]
        self.pose_pool = None
        if mixed_starts:
            base = ROOT / "G1_work/runs/bones-seed-paper-129514-20261127/references"
            names = [r["joint_name"] for r in joint_rows()]
            poses = [self.start_pose]
            for clip in cfg["standing_frames"]:
                with np.load(base / clip, allow_pickle=False) as ref:
                    if ref["joint_names"].tolist() != names:
                        raise ValueError(f"参考首帧关节顺序有差异 {clip}")
                    pose = self.start_pose.clone()
                    pose[s.pos] = torch.as_tensor(
                        ref["joint_pos"][0], device=device, dtype=pose.dtype
                    )
                    pose[3:7] = torch.as_tensor(
                        ref["root_quat_w"][0], device=device, dtype=pose.dtype
                    )
                    poses.append(pose)
            self.pose_pool = torch.stack(poses)
        self.origin = torch.zeros(n, 3, device=device)
        self.heading = torch.zeros(n, device=device)
        self.pelvis_up_start = torch.zeros(n, 3, device=device)
        self.torso_up_start = torch.zeros(n, 3, device=device)
        self.start_lower = torch.zeros(n, 15, device=device)
        self.start_joints = torch.zeros(n, 29, device=device)
        self.prev_dq = torch.zeros(n, 29, device=device)
        self.calm_stand = bool(cfg.get("calm_stand", False))
        self.ref_anchor = bool(cfg.get("ref_anchor", False))
        if self.ref_anchor:
            self.decoder = LatentDecoderAction(
                n, device, beta=0.25, alpha=0.55, residual_limit=1.6
            )
            self.anchor = RefAnchor(device)
        elif self.calm_stand:
            self.decoder = LatentDecoderAction(
                n, device, beta=0.45, alpha=0.65, residual_limit=1.5
            )
            self.anchor = None
        else:
            self.decoder = LatentDecoderAction(n, device)
            self.anchor = None
        self.task = TaskState(n, device)
        self.feet = [
            s.model.site("robot/" + side + "_foot").id for side in ("left", "right")
        ]
        self.wall_capsules = [
            s.model.geom("robot/" + side + "_" + part + "_collision").id
            for side in ("left", "right")
            for part in ("hand", "wrist")
        ]
        self.reference_pose = (
            ReferencePose(cfg["pose_reference"], device)
            if cfg.get("pose_reference")
            else None
        )
        self.level = 1
        self.ranges = torch.tensor(cfg["target_ranges"], device=device)
        self.arms = (
            ArmTrajectory(
                device,
                cfg.get("whole_body_reference", False),
                calm_stand=self.calm_stand,
                ref_anchor=self.ref_anchor,
            )
            if cfg.get("timed_arms")
            else None
        )
        self.train_support = self.arms is not None and cfg.get(
            "timed_arm_support", False
        )
        self.missed_press = torch.zeros(n, dtype=torch.bool, device=device)
        if self.train_support:
            force_cfg = yaml.safe_load((CONFIGS / "force_trigger.yaml").read_text())
            self.push_ticks = round(force_cfg["push_timeout_s"] / self.arms.dt)
        self.distal = distal_sign(s.model, s.hand_geom)
        if self.arms is not None:
            self.ranges[:, 2, 0].clamp_(min=-0.05)
        self.max_ticks = 1000 if self.arms is not None else 300
        self.episode_ticks = torch.full((n,), 300, dtype=torch.long, device=device)
        self.extra_target = torch.zeros(n, device=device, dtype=torch.bool)
        self.touched_wall = torch.zeros_like(self.extra_target)
        self.max_drift = torch.zeros(n, device=device)
        self.protrusion = torch.full((n, 1), 0.06, device=device)
        self.delay = torch.zeros_like(self.extra_target)
        self.encoder_bias = torch.zeros(n, 29, device=device)
        self.target_bias = torch.zeros(n, 3, device=device)
        self.disturbance = torch.zeros(n, 3, device=device)
        self.disturbance_tick = torch.zeros(n, device=device, dtype=torch.long)
        self.limits = yaml.safe_load((CONFIGS / "robot_limits.yaml").read_text())
        live = json.loads(
            (ROOT / "checkpoint_test/configs/live_limits.a483.json").read_text()
        )
        rows = joint_rows()
        self.soft = torch.tensor(
            [r["soft_joint_limit_rad"] for r in rows], device=device
        )
        self.torque_limit = torch.tensor(
            [
                min(live["max_motor_torque_nm"], *map(abs, r["torque_limit_nm"]))
                for r in rows
            ],
            device=device,
        )
        self.face = torch.zeros(n, 3, device=device)
        self.inward = torch.zeros_like(self.face)
        self.goal_local = torch.zeros_like(self.face)
        self.idle = torch.zeros_like(self.face)
        self.arm_start = torch.zeros(n, 14, device=device)
        self.arm_integral = torch.zeros(n, 7, device=device)
        self.previous_hand_center = torch.zeros_like(self.face)
        self.return_start = torch.zeros_like(self.face)
        self.arm_joints = [
            s.model.joint("robot/" + r["joint_name"]).id for r in rows[22:]
        ]
        self.foot_start = torch.zeros(n, 2, 3, device=device)
        self.foot_heading = torch.zeros(n, 2, device=device)
        self.prev_u = torch.zeros(n, 32, device=device)
        self.forces = torch.zeros(n, 5, device=device)
        self.clearance = torch.tensor([0.085, 0.0, 0.10, 0.0], device=device)
        self.reset(torch.arange(n, device=device))

    def foot_yaw(self):
        mat = self.scene.data.site_xmat[:, self.feet]
        return torch.atan2(mat[:, :, 1, 0], mat[:, :, 0, 0])

    def hand_front(self):
        s = self.scene
        axis = s.data.geom_xmat[:, s.hand_geom, :, 2]
        radius, half = s.model.geom_size[s.hand_geom, :2]
        if self.arms is not None:
            return hand_path_point(
                s.data.geom_xpos[:, s.hand_geom],
                axis,
                self.inward,
                radius,
                half,
                self.distal,
            )
        sign = (axis * self.inward).sum(1, keepdim=True).sign()
        return (
            s.data.geom_xpos[:, s.hand_geom] + sign * half * axis + radius * self.inward
        )

    def arm_wall_gaps(self):
        """两手和双腕各自到墙前平面的净距，正值表示分离。"""
        s = self.scene
        geoms = self.wall_capsules
        axis = s.data.geom_xmat[:, geoms, :, 2]
        sizes = s.sim.get_default_field("geom_size")[geoms]
        normal = self.inward[:, None, :]
        extent = sizes[:, 0] + sizes[:, 1] * (axis * normal).sum(-1).abs()
        to_face = ((self.face[:, None, :] - s.data.geom_xpos[:, geoms]) * normal).sum(
            -1
        )
        return to_face + self.protrusion - extent

    def reset(self, ids):
        s, d = self.scene, self.scene.data
        s.sim.reset(ids)
        pose = self.start_pose.expand(len(ids), -1).clone()
        if self.pose_pool is not None:
            choice = torch.randint(1, 6, (len(ids),), device=self.device) * (
                torch.rand(len(ids), device=self.device) < 0.30
            )
            pose = self.pose_pool[choice]
            pose[:, s.pos] += torch.empty_like(pose[:, s.pos]).uniform_(-0.03, 0.03)
            pose[:, :2] += torch.empty_like(pose[:, :2]).uniform_(-0.02, 0.02)
            ref = matrix_from_quat(pose[:, 3:7])
            yaw = torch.empty_like(pose[:, 0]).uniform_(
                -math.radians(5), math.radians(5)
            )
            shift = yaw - torch.atan2(ref[:, 1, 0], ref[:, 0, 0])
            zeros = torch.zeros_like(yaw)
            pose[:, 3:7] = quat_mul(
                quat_from_euler_xyz(zeros, zeros, shift), pose[:, 3:7]
            )
            d.qpos[ids] = pose
            s.sim.forward()
            soles = (s.foot_side > 0).nonzero().flatten()
            sizes = s.sim.get_default_field("geom_size")[soles]
            bottom = (
                d.geom_xpos[ids[:, None], soles, 2]
                - sizes[:, 0]
                - d.geom_xmat[ids[:, None], soles, 2, 2].abs() * sizes[:, 1]
            )
            pose[:, 2] -= bottom.amin(1)
        d.qpos[ids] = pose
        d.ctrl[ids[:, None], s.ctrl] = pose[:, s.pos]
        self.origin[ids] = pose[:, :3]
        rotation = matrix_from_quat(pose[:, 3:7])
        self.heading[ids] = torch.atan2(rotation[:, 1, 0], rotation[:, 0, 0])
        self.sample_target(ids)
        self.max_drift[ids] = 0.0
        self.touched_wall[ids] = False
        self.extra_target[ids] = (self.level == 3) & (
            torch.rand(len(ids), device=self.device) < 0.30
        )
        if self.arms is not None:
            self.episode_ticks[ids] = 500 * (1 + self.extra_target[ids].long())
        if self.level == 3:
            self.delay[ids] = torch.rand(len(ids), device=self.device) < 0.5
            self.encoder_bias[ids] = torch.empty(
                len(ids), 29, device=self.device
            ).uniform_(-0.015, 0.015)
            self.disturbance_tick[ids] = torch.randint(
                50, 240, (len(ids),), device=self.device
            )
            angle = 2 * math.pi * torch.rand(len(ids), device=self.device)
            mag = 15 * torch.rand(len(ids), device=self.device)
            self.disturbance[ids, :2] = torch.stack(
                (mag * angle.cos(), mag * angle.sin()), 1
            )
        s.sim.forward()
        self.pelvis_up_start[ids] = d.xmat[ids, s.pelvis, 2, :]
        self.torso_up_start[ids] = d.xmat[ids, s.torso, 2, :]
        self.start_lower[ids] = pose[:, s.pos[:15]]
        self.start_joints[ids] = pose[:, s.pos]
        self.prev_dq[ids] = 0
        self.idle[ids] = self.hand_front()[ids]
        self.arm_start[ids] = pose[:, s.pos[15:]]
        self.arm_integral[ids] = 0
        self.previous_hand_center[ids] = d.geom_xpos[ids, s.hand_geom]
        self.foot_start[ids] = d.site_xpos[:, self.feet][ids]
        self.foot_heading[ids] = self.foot_yaw()[ids]
        self.prev_u[ids] = 0
        self.forces[ids] = 0
        self.task.reset(ids)
        self.missed_press[ids] = False
        self.decoder.reset(self.sensor()[ids], matrix_from_quat(d.qpos[ids, 3:7]), ids)

    def sample_target(self, ids):
        s = self.scene
        limits = self.ranges[self.level - 1]
        unit = torch.rand(len(ids), 4, device=self.device)
        if self.arms is not None:
            # 连续采样，增加最远、最偏及最高键位附近的回合。
            unit[:, :3] = 0.5 - 0.5 * torch.cos(math.pi * unit[:, :3])
            if self.train_support and self.level == 3:
                # 同时靠近三轴边缘的键位需要更大的躯干补偿，保留七成原分布。
                xyz = unit[:, :3]
                ends = torch.where(xyz < 0.5, 0.24 * xyz, 1 - 0.24 * (1 - xyz))
                xyz.copy_(torch.where(torch.rand_like(unit[:, :1]) < 0.30, ends, xyz))
                if self.arms.whole_body or self.calm_stand or self.ref_anchor:
                    # 近墙时肘部回收空间小，同时覆盖键面中部和两侧。
                    near = torch.rand_like(xyz)
                    near[:, 0] *= 0.25
                    near_wall = torch.rand_like(unit[:, :1]) < 0.25
                    xyz.copy_(torch.where(near_wall, near, xyz))
        sample = limits[:, 0] + unit * (limits[:, 1] - limits[:, 0])
        self.goal_local[ids] = sample[:, :3]
        self.face[ids] = self.origin[ids] + horizontal(
            sample[:, :3], -self.heading[ids]
        )
        yaw = self.heading[ids] + sample[:, 3].deg2rad()
        self.inward[ids] = torch.stack((yaw.cos(), yaw.sin(), torch.zeros_like(yaw)), 1)
        s.place(self.face[ids], yaw, ids, self.protrusion[ids])
        if self.level >= 2:
            self.target_bias[ids] = torch.empty(
                len(ids), 3, device=self.device
            ).uniform_(-0.012, 0.012)

    def enter_level(self, level):
        """在整批新回合开始前随机化各世界的物理量，保留原资产参数作为采样中心。"""
        if level not in (2, 3):
            raise ValueError("课程阶段应为 2 或 3")
        s = self.scene
        m, sim = s.model, s.sim
        fields = ["geom_friction", "jnt_stiffness", "dof_damping"]
        if level == 3:
            fields += [
                "body_mass",
                "body_ipos",
                "body_inertia",
                "actuator_gainprm",
                "actuator_biasprm",
            ]
        groups = recompute_groups(tuple(fields), m)
        if level == 3:
            fields += [
                "body_subtreemass",
                "tendon_length0",
                "eq_data",
                "cam_pos0",
                "cam_poscom0",
                "cam_mat0",
                "light_pos0",
                "light_poscom0",
                "light_dir0",
                "dof_invweight0",
                "body_invweight0",
                "tendon_invweight0",
                "actuator_acc0",
            ]
        sim.expand_model_fields(tuple(fields))
        pm = sim.model

        def uniform(lo, hi):
            return torch.empty(self.n, 1, device=self.device).uniform_(lo, hi)

        feet = (s.foot_side > 0).nonzero().flatten()
        pm.geom_friction[:, feet, 0] = uniform(0.55, 1.30)
        slide = m.joint("button_slide")
        pm.jnt_stiffness[:, slide.id] = uniform(200, 550).flatten()
        pm.dof_damping[:, slide.dofadr.item()] = uniform(2, 10).flatten()
        self.protrusion = uniform(0.045, 0.075)
        if level == 3:
            bag = int(m.geom_bodyid[m.geom("robot/backpack_collision").id])
            scale = 1 + uniform(-0.6, 0.6) / m.body_mass[bag]
            pm.body_mass[:, bag] = scale.flatten() * m.body_mass[bag]
            pm.body_inertia[:, bag] = scale * sim.get_default_field("body_inertia")[bag]
            pm.body_ipos[:, bag] = sim.get_default_field("body_ipos")[
                bag
            ] + torch.empty_like(self.face).uniform_(-0.025, 0.025)
            kp, kd = uniform(0.85, 1.15), uniform(0.85, 1.35)
            pm.actuator_gainprm[:, s.ctrl, 0] = (
                kp * sim.get_default_field("actuator_gainprm")[s.ctrl, 0]
            )
            pm.actuator_biasprm[:, s.ctrl, 1] = (
                kp * sim.get_default_field("actuator_biasprm")[s.ctrl, 1]
            )
            pm.actuator_biasprm[:, s.ctrl, 2] = (
                kd * sim.get_default_field("actuator_biasprm")[s.ctrl, 2]
            )
            arm = s.vel[22:26]
            pm.dof_damping[:, arm] = sim.get_default_field("dof_damping")[
                arm
            ] + uniform(0, 2.5)
            sim.recompute_constants(groups)
        self.level = level
        self.reset(torch.arange(self.n, device=self.device))

    def sensor(self):
        sensor = self.scene.sensor()
        sensor[:, 6:35] += self.encoder_bias
        return sensor

    def waypoint_offset(self):
        return self.arms.approach_offset(
            self.goal_local,
            self.task.stage,
            self.task.age,
            horizontal(self.idle - self.origin, self.heading),
            horizontal(self.inward, self.heading),
        )

    def observe(self):
        s, d, t = self.scene, self.scene.data, self.task
        history = self.decoder.obs_normalizer(
            self.decoder.current_history(self.sensor())
        ).flatten(1)
        rot = matrix_from_quat(d.qpos[:, 3:7])
        yaw = torch.atan2(rot[:, 1, 0], rot[:, 0, 0])
        # 用双足中点的初始位置和当前足相对骨盆的位置重建骨盆平移。
        foot_offset = (d.site_xpos[:, self.feet] - d.qpos[:, None, :3]).mean(1)
        pelvis_est = self.foot_start.mean(1) - foot_offset
        noise = self.target_bias
        if self.level >= 2:
            noise = noise + torch.empty_like(noise).uniform_(-0.002, 0.002)
        unshifted = self.calm_stand or self.ref_anchor
        if self.arms is not None and not unshifted:
            noise = noise + horizontal(self.waypoint_offset(), -self.heading)
        progress = (
            self.arms.phase(self.goal_local, t.stage, t.age)
            if self.arms is not None and unshifted
            else (t.age / 300).clamp(max=1)
        )
        goal = torch.cat(
            (
                self.goal_local + horizontal(noise, self.heading),
                horizontal(self.face + noise - pelvis_est, yaw),
                horizontal(-self.inward, yaw)[:, :2],
                F.one_hot(t.stage, 4),
                progress[:, None],
                (t.stage >= Stage.RETRACT)[:, None],
                self.clearance[t.stage, None],
            ),
            1,
        )
        hand = self.hand_front()
        physics = torch.cat(
            (
                d.qpos[:, 2:3],
                d.qvel[:, :3],
                (d.site_xpos[:, self.feet] - self.foot_start).flatten(1),
                self.face - hand,
                d.qpos[:, s.slide, None],
                d.qvel[:, -1:],
                t.hold[:, None] * 0.02,
                self.forces / 100,
                d.actuator_force[:, s.ctrl] / self.torque_limit,
            ),
            1,
        )
        return TensorDict(
            dict(history=history, goal=goal, physics=physics), batch_size=[self.n]
        )

    def step(self, u):
        s, d, t = self.scene, self.scene.data, self.task
        prev_raw = self.decoder.decoder_last_joint_action.clone()
        drive = u
        phase = None
        motor_goal = ref_pose = ref_R_delta = None
        pelvis_rot_cur = matrix_from_quat(d.qpos[:, 3:7])
        if self.arms is not None:
            waypoint, phase = self.arms.sample(
                self.goal_local, t.stage, t.age, self.arm_start
            )
            if self.anchor is not None:
                rel_rot = (
                    pelvis_rot_cur.transpose(1, 2) @ self.decoder.reference_rotation
                )
                motor_goal, ref_pose, ref_R_delta = self.anchor.motion_goal(
                    self.goal_local, t.stage, t.age, rel_rot, self.start_joints
                )
                drive = u * self.anchor.drive_fraction(t.stage, phase)[:, None]
            else:
                drive = (
                    u
                    * self.arms.drive_fraction(t.stage, phase, self.goal_local)[:, None]
                )
        raw = self.decoder(self.sensor(), drive, pelvis_rot_cur, motor_goal=motor_goal)
        desired = (
            s.offset
            + torch.where(self.delay[:, None], prev_raw, raw) * s.scale
            - self.encoder_bias
        )
        if self.arms is not None:
            shift = horizontal(self.waypoint_offset(), -self.heading)
            hand = self.hand_front()
            hand_local = horizontal(hand - self.origin, self.heading)
            self.return_start = torch.where(
                ((t.stage == Stage.RETRACT) & (t.age == 0))[:, None],
                hand_local,
                self.return_start,
            )
            path = self.arms.hand_target(
                self.goal_local,
                t.stage,
                t.age,
                phase,
                horizontal(self.idle - self.origin, self.heading),
                horizontal(self.inward, self.heading),
                self.return_start,
            )
            error = horizontal(path, -self.heading) + self.origin - hand
            jacobian = torch.linalg.cross(
                d.xaxis[:, self.arm_joints],
                hand[:, None] - d.xanchor[:, self.arm_joints],
            )
            center = d.geom_xpos[:, s.hand_geom]
            speed = (center - self.previous_hand_center) / self.arms.dt
            self.previous_hand_center.copy_(center)
            desired = self.arms.command(
                desired,
                d.ctrl[:, s.ctrl],
                waypoint,
                self.goal_local,
                t.stage,
                phase,
                error,
                jacobian,
                self.arm_integral,
                speed,
                d.qfrc_bias[:, s.vel[15:]],
                self.face - hand,
                self.inward,
                d.qpos[:, s.pos] if self.arms.whole_body else None,
            )
        s.set_target(
            desired, (self.delay & (t.elapsed == 0)) if self.level == 3 else None
        )
        if self.level == 3:
            age = t.elapsed - self.disturbance_tick
            d.xfrc_applied[:, s.torso, :3] = (
                self.disturbance * ((age >= 0) & (age < 10))[:, None]
            )
        hand0, feet0 = self.hand_front(), d.site_xpos[:, self.feet].clone()
        if self.train_support:
            gap_before = self.arm_wall_gaps()
            torso_up_before = d.xmat[:, s.torso, 2, 2].clone()
            push_expired = (t.stage == Stage.PUSH) & (t.age + 1 >= self.push_ticks)
        else:
            push_expired = None
        stage = t.stage
        forces = torch.zeros_like(self.forces)
        pressed = torch.ones_like(t.stage, dtype=torch.bool)
        for _ in range(4):
            s.sim.step()
            sample = s.contact_forces(include_ground=True)
            forces = torch.maximum(forces, sample)
            pressed &= (sample[:, 0] > 0.5) & (d.qpos[:, s.slide] >= TRIGGER)
        self.forces = forces
        s.sim.forward()
        feet = d.site_xpos[:, self.feet]
        hand = self.hand_front()
        delta = self.face - hand
        gap = (delta * self.inward).sum(1)
        lateral = (delta - gap[:, None] * self.inward).norm(dim=1)
        pre = (delta - 0.085 * self.inward).norm(dim=1)
        pre_reward = (
            pre
            if self.arms is None
            else (delta + shift - 0.085 * self.inward).norm(dim=1)
        )
        idle = (hand - self.idle).norm(dim=1)
        tilt = d.xmat[:, s.pelvis, 2, 2].clamp(-1, 1).acos()
        up = d.xmat[:, [s.torso, s.pelvis], 2, 2].amin(1)
        stable = (
            (tilt < math.radians(6))
            & (d.qvel[:, :2].norm(dim=1) < 0.08)
            & (sample[:, 2:4] > 1).all(1)
        )
        trigger, success = t.advance(
            pre,
            gap,
            idle,
            d.qpos[:, s.slide],
            pressed,
            stable,
            forces[:, 1],
            trajectory_ready=None if phase is None else phase >= 1,
            push_load_met=None
            if self.arms is None
            else forces[:, 0] >= self.arms.stop_force,
            push_expired=push_expired,
        )
        fall = below_fall_height(d.qpos[:, 2], self.goal_local[:, 2], self.limits) | (
            up < math.cos(math.radians(35))
        )
        drift = (feet[:, :, :2] - self.foot_start[:, :, :2]).norm(dim=2).amax(1)
        wall = (forces[:, 1] > self.limits["wall_impact_n"]) | (t.wall_ticks > 5)
        failed = (
            fall
            | wall
            | (drift > self.limits["foot_displacement_m"])
            | (forces[:, 4] > 1)
        )
        if self.train_support:
            missed_now = push_expired & ~trigger
            self.missed_press |= missed_now
            failed = failed | (success & self.missed_press)
        old_peak = self.max_drift
        first_wall = (forces[:, 1] > 1.0) & ~self.touched_wall
        self.max_drift = torch.maximum(old_peak, drift)
        self.touched_wall |= forces[:, 1] > 1.0
        completed = success & ~failed
        another = completed & self.extra_target & (t.elapsed < self.episode_ticks)
        success = completed & ~self.extra_target
        done, timeout = episode_end(t.elapsed, success, failed, self.episode_ticks)
        foot_angle = self.foot_yaw() - self.foot_heading
        r = reward(
            self,
            stage,
            pre_reward,
            gap,
            lateral,
            (hand0 - self.idle).norm(dim=1),
            idle,
            (hand - hand0).norm(dim=1) / 0.02,
            (feet - feet0) / 0.02,
            torch.atan2(foot_angle.sin(), foot_angle.cos()),
            forces,
            tilt,
            d.actuator_force[:, s.ctrl],
            u,
            raw - prev_raw,
            trigger,
            completed,
            failed,
        )
        if self.reference_pose is not None:
            if self.arms is not None and self.arms.whole_body:
                target = waypoint
            else:
                target = self.reference_pose.at(self.goal_local[:, 2], stage, pre, idle)
                if self.arms is not None:
                    target[:, 15:] = waypoint
            r += self.reference_pose.adjustment(
                d.qpos[:, s.pos], target, trigger & ~failed
            )
        if self.arms is not None:
            arm_error = (d.qpos[:, s.pos[15:]] - waypoint[:, -14:]).square()
            r -= 0.02 * (
                12 * arm_error[:, :7].mean(1)
                + 12 * arm_error[:, 7:].mean(1)
                + 8 * arm_error[:, 3]
                + 8 * arm_error[:, -3:].mean(1)
            )
            r -= 0.02 * 12 * (stage == Stage.APPROACH) * (forces[:, 0] > 0.5)
        if self.arms is not None and self.anchor is not None:
            pelvis_rot = d.xmat[:, s.pelvis]
            cur_yaw = torch.atan2(pelvis_rot[:, 1, 0], pelvis_rot[:, 0, 0])
            dyaw = cur_yaw - self.heading
            pelvis_yaw = torch.atan2(dyaw.sin(), dyaw.cos())
            ref_pelvis_yaw = torch.atan2(ref_R_delta[:, 1, 0], ref_R_delta[:, 0, 0])
            pelvis_rel_tilt = (
                (pelvis_rot[:, 2, :] * self.pelvis_up_start)
                .sum(1)
                .clamp(-1, 1)
                .acos()
            )
            pelvis_delta = horizontal(d.qpos[:, :3] - self.origin, self.heading)
            envelope = (
                (self.anchor.drive_fraction(stage, phase) - 0.15) / 0.85
            ).clamp(0.0, 1.0)
            mix = self.anchor.mix(self.goal_local)[:, None]
            ref_tgt = torch.lerp(self.anchor.targets[0], self.anchor.targets[1], mix)
            target_offset = (self.goal_local - ref_tgt).norm(dim=1)
            extra_x = (self.goal_local[:, 0] - ref_tgt[:, 0]).relu()
            dq_now = d.qvel[:, s.vel]
            r += ref_anchor_reward(
                pelvis_delta,
                d.qvel[:, :2],
                d.qvel[:, 3:6],
                pelvis_rel_tilt,
                pelvis_yaw,
                ref_pelvis_yaw,
                d.qpos[:, s.pos],
                ref_pose,
                dq_now,
                self.prev_dq,
                u,
                self.prev_u,
                stage,
                envelope,
                target_offset=target_offset,
                extra_x=extra_x,
                approach_overtime=(stage == Stage.APPROACH) & (phase >= 1.0),
            )
            self.prev_dq.copy_(dq_now)
        elif self.arms is not None and self.calm_stand:
            pelvis_rot = d.xmat[:, s.pelvis]
            torso_rot = d.xmat[:, s.torso]
            cur_yaw = torch.atan2(pelvis_rot[:, 1, 0], pelvis_rot[:, 0, 0])
            dyaw = cur_yaw - self.heading
            pelvis_yaw = torch.atan2(dyaw.sin(), dyaw.cos())
            cur_torso_yaw = torch.atan2(torso_rot[:, 1, 0], torso_rot[:, 0, 0])
            dtyaw = cur_torso_yaw - self.heading
            torso_yaw = torch.atan2(dtyaw.sin(), dtyaw.cos())
            pelvis_rel_tilt = (
                (pelvis_rot[:, 2, :] * self.pelvis_up_start)
                .sum(1)
                .clamp(-1, 1)
                .acos()
            )
            torso_rel_tilt = (
                (torso_rot[:, 2, :] * self.torso_up_start)
                .sum(1)
                .clamp(-1, 1)
                .acos()
            )
            pelvis_delta = horizontal(d.qpos[:, :3] - self.origin, self.heading)
            envelope = self.arms.reach_envelope(self.goal_local, stage, phase)
            q_lower = d.qpos[:, s.pos[:15]]
            r -= calm_stand_cost(
                pelvis_delta,
                d.qvel[:, :2],
                d.qvel[:, 3:6],
                pelvis_rel_tilt,
                pelvis_yaw,
                torso_rel_tilt,
                q_lower,
                self.start_lower,
                d.qvel[:, s.vel[:15]],
                u,
                self.prev_u,
                envelope,
                torso_yaw=torso_yaw,
            )
            r += calm_stand_bonus(
                pelvis_delta,
                d.qvel[:, :2],
                d.qvel[:, 3:6],
                pelvis_rel_tilt,
                pelvis_yaw,
                torso_rel_tilt,
                u,
                stage,
                envelope,
                torso_yaw=torso_yaw,
                q_lower=q_lower,
                q_lower_start=self.start_lower,
            )
        if self.level >= 2:
            gaps = self.arm_wall_gaps()
            r -= placement_cost(
                old_peak, self.max_drift, drift, first_wall, gaps.amin(1)
            )
            if self.train_support:
                r -= support_cost(
                    (feet - feet0)[:, :, :2].norm(dim=2),
                    sample[:, 2:4],
                    old_peak,
                    self.max_drift,
                    gap_before,
                    gaps,
                    torso_up_before,
                    d.xmat[:, s.torso, 2, 2],
                )
        if self.train_support:
            r -= 8.0 * missed_now
        if self.level == 3:
            previous_pre = (self.face - hand0 - 0.085 * self.inward).norm(dim=1)
            peak_growth = (self.max_drift - 0.015).relu() - (old_peak - 0.015).relu()
            r += height_reward(
                self.goal_local[:, 2],
                stage,
                gap,
                lateral,
                ((hand - hand0) * self.inward).sum(1),
                previous_pre - pre,
                (feet[:, :, :2] - feet0[:, :, :2]).norm(dim=2),
                forces[:, 2:4] > 1.0,
                peak_growth,
                first_wall,
            )
        self.prev_u.copy_(u)
        pelvis_delta_y = horizontal(d.qpos[:, :3] - self.origin, self.heading)[:, 1]
        metrics = dict(
            wall_episodes=done & self.touched_wall,
            drift_sum=done * self.max_drift,
            episodes=done,
            failures=failed,
            falls=fall,
            low_below_previous_height=(self.goal_local[:, 2] < DEEP_BUTTON_Z_M)
            & (d.qpos[:, 2] < self.limits["fall_height_m"]),
            wall_failures=wall,
            timeouts=timeout,
            successes=success,
            reached_settle=(stage == Stage.RETRACT)
            & (t.stage == Stage.SETTLE)
            & ~failed,
            triggers=trigger & ~failed,
            reached_push=(stage == Stage.APPROACH) & (t.stage == Stage.PUSH),
            u_norm_sum=u.norm(dim=1),
            pelvis_abs_y_sum=pelvis_delta_y.abs(),
        )
        if another.any():
            ids = another.nonzero().flatten()
            self.sample_target(ids)
            self.extra_target[ids] = False
            self.task.stage[ids] = Stage.APPROACH
            self.task.age[ids] = self.task.hold[ids] = 0
            s.sim.forward()
            if self.arms is not None:
                self.arm_integral[ids] = 0
                self.arm_start[ids] = d.qpos[:, s.pos[15:]][ids]
                self.idle[ids] = self.hand_front()[ids]
        return r, done, timeout, metrics
