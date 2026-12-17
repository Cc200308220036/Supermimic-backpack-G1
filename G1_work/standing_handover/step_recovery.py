"""在自由基座仿真中根据质心和足底反馈执行一次恢复跨步。"""

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .control import smoothstep


CONTROL_DT = 0.004
UNLOAD_S = 0.60
LATERAL_UNLOAD_S = 0.85
SWING_S = 0.52
STEP_HEIGHT_M = 0.045
STEP_TRIGGER_M = 0.033
MIN_CONTACT_N = 10.0


class FootContacts:
    def __init__(self, controller):
        self.model = controller.model
        self.ground = controller.ground_geoms
        self.side_by_geom = {
            geom: side for side, geoms in enumerate(controller.foot_geoms) for geom in geoms
        }
        self.wrench = np.empty(6)

    def loads(self, data):
        loads = np.zeros(2)
        for index, contact in enumerate(data.contact):
            if contact.efc_address < 0:
                continue
            if contact.geom1 in self.ground:
                geom = contact.geom2
            elif contact.geom2 in self.ground:
                geom = contact.geom1
            else:
                continue
            mujoco.mj_contactForce(self.model, data, index, self.wrench)
            if self.wrench[0] <= 0:
                continue
            side = self.side_by_geom.get(geom)
            if side is None:
                raise RuntimeError(f"足底之外的部位接地 {self.model.geom(geom).name}")
            loads[side] += self.wrench[0]
        return loads


class RecoveryStep:
    def __init__(self, controller, data, feet, package):
        self.controller = controller
        self.model = controller.model
        self.feet = feet
        self.package = package
        self.legs = package.geometry.index.reshape(2, 6)
        self.center = data.subtree_com[controller.anchor].copy()
        self.root = data.qpos[:7].copy()
        self.foot_start = data.site_xpos[feet].copy()
        self.foot_rotation = data.site_xmat[feet].reshape(2, 3, 3).copy()
        forward = data.xmat[controller.anchor].reshape(3, 3)[:2, 0].copy()
        forward /= np.linalg.norm(forward)
        self.heading = np.column_stack((forward, [-forward[1], forward[0]]))
        self.weight = -self.model.opt.gravity[2] * self.model.body_subtreemass[controller.anchor]
        standing_height = self.center[2] - self.foot_start[:, 2].mean()
        self.omega = np.sqrt(-self.model.opt.gravity[2] / standing_height)
        self.com_jac = np.zeros((3, self.model.nv))
        self.work = mujoco.MjData(self.model)
        self.jac = np.zeros((6, self.model.nv))
        self.last_target_q = data.qpos[controller.qpos].copy()
        # 离散力矩控制的速度反馈按执行器等效惯量限幅，避免接地后关节振荡。
        damping_limit = 0.8 * self.model.dof_armature[controller.qvel] / CONTROL_DT
        self.kd = np.minimum(1.45 * package.kd, damping_limit)
        self.swing = None
        self.started = None
        self.transfer_started = None
        self.swing_started = None
        self.target = None
        self.lateral_step = False
        self.liftoff = None
        self.stance_load_at_liftoff = None
        self.peak_clearance = 0.0
        self.landing = None
        self.landing_center = None

    def update(self, data, loads):
        c = self.controller
        mujoco.mj_jacSubtreeCom(self.model, data, self.com_jac, c.anchor)
        center = data.subtree_com[c.anchor]
        velocity = self.com_jac @ data.qvel
        # 线性倒立摆的捕获点用于判断质心是否需要新的支撑位置。
        capture = center[:2] + velocity[:2] / self.omega
        excursion = self.heading.T @ (capture - self.center[:2])
        if self.swing is None:
            if np.linalg.norm(excursion) < STEP_TRIGGER_M or np.min(loads) < MIN_CONTACT_N:
                return None
            self.lateral_step = abs(excursion[1]) > abs(excursion[0])
            if self.lateral_step:
                self.swing = int(excursion[1] < 0)
            else:
                # 选膝关节弯曲更大的腿承重，给支撑腿留出伸展余量。
                knee = [c.layout["joint_names"].index(f"{side}_knee_joint")
                        for side in ("left", "right")]
                self.swing = int(np.argmin(data.qpos[c.qpos[knee]]))
            self.started = data.time
            self.foot_start = data.site_xpos[self.feet].copy()
            self.target = self.choose_target(excursion)

        swing, stance = self.swing, 1 - self.swing
        if self.transfer_started is None:
            side_speed = abs(self.heading[:, 1] @ velocity[:2])
            moving_sideways = side_speed > 0.045 or np.min(loads) < 0.16 * self.weight
            if self.lateral_step and moving_sideways:
                if data.time - self.started > 0.9:
                    raise RuntimeError("侧向移动尚未减缓到可转移承重的范围")
                return None
            self.transfer_started = data.time
            self.foot_start = data.site_xpos[self.feet].copy()

        elapsed = data.time - self.transfer_started
        unload_time = LATERAL_UNLOAD_S if self.lateral_step else UNLOAD_S
        support = self.foot_start.copy()
        active = [0, 1]
        goal_center = self.center.copy()
        goal_center[2] -= 0.080 * smoothstep(elapsed / unload_time)
        if self.landing is None:
            if self.lateral_step:
                support[stance] = data.site_xpos[self.feet[stance]]
                support[stance, 2] = self.foot_start[stance, 2]
            centered = self.foot_start[stance, :2] * 0.92 + self.center[:2] * 0.08
            centered += support[stance, :2] - self.foot_start[stance, :2]
            goal_center[:2] += smoothstep(elapsed / unload_time) * (centered - self.center[:2])
            capture_y = abs(self.heading[:, 1] @ (capture - support[stance, :2]))
            ready = (elapsed >= unload_time and loads[swing] < 0.22 * self.weight
                     and (not self.lateral_step or capture_y < 0.028))
            if self.swing_started is None and ready:
                self.swing_started = data.time
            if self.swing_started is None and elapsed > 1.8:
                raise RuntimeError("双脚承重未完成向支撑腿转移")
            if self.swing_started is not None:
                active = [stance]
                swing_elapsed = data.time - self.swing_started
                progress = np.clip(swing_elapsed / SWING_S, 0.0, 1.0)
                travel = self.target - self.foot_start[swing]
                blend = smoothstep(progress)
                support[swing] += blend * travel
                if not self.lateral_step:
                    forward = self.heading[:, 0]
                    shift_to_landing = 0.48 * smoothstep((progress - 0.35) / 0.65)
                    goal_center[:2] += shift_to_landing * forward * (forward @ (self.target[:2] - centered))
                phase = 2 * np.pi * progress
                if progress < 1:
                    support[swing, 2] += STEP_HEIGHT_M * (1 - np.cos(phase)) / 2
                support[swing, 2] -= min(0.06, 0.23 * max(0.0, swing_elapsed - SWING_S))
                clearance = data.site_xpos[self.feet[swing], 2] - self.foot_start[swing, 2]
                self.peak_clearance = max(self.peak_clearance, float(clearance))
                if self.liftoff is None and loads[swing] < MIN_CONTACT_N and clearance > 0.012:
                    self.liftoff = data.time
                    self.stance_load_at_liftoff = float(loads[stance])
                if self.liftoff is not None and progress > 0.7 and loads[swing] >= MIN_CONTACT_N:
                    self.landing = (data.time, data.site_xpos[self.feet[swing]].copy())
                    self.landing_center = goal_center.copy()
                    self.foot_start[stance] = support[stance]
                if swing_elapsed > SWING_S + 0.35 and self.landing is None:
                    raise RuntimeError("摆动脚未在规定时间内落地承重")

        if self.landing is not None:
            active = [0, 1]
            support[swing] = self.landing[1]
            blend = smoothstep((data.time - self.landing[0]) / 0.6)
            support[swing, 2] = self.foot_start[swing, 2] - 0.008 * (1 - blend)
            goal_center[:2] = (1 - blend) * self.landing_center[:2] + blend * support[:, :2].mean(axis=0)
            goal_center[2] = self.landing_center[2] + 0.055 * blend

        return self.solve(data, support, active, goal_center, velocity)

    def choose_target(self, excursion):
        swing = self.swing
        travel = np.clip(3.5 * excursion, [-0.24, -0.20], [0.24, 0.20])
        opposite = 1 - swing
        separation = self.heading.T @ (self.foot_start[swing, :2] - self.foot_start[opposite, :2])
        side = 1 if swing == 0 else -1
        travel[1] = side * np.clip(side * (separation[1] + travel[1]), 0.14, 0.30) - separation[1]
        target = self.foot_start[swing].copy()
        target[:2] += self.heading @ travel
        return target

    def solve(self, data, feet_goal, active, goal_center, velocity):
        model, c = self.model, self.controller
        center = data.subtree_com[c.anchor]
        error = goal_center - center
        work = self.work
        work.qpos[:] = data.qpos
        work.qpos[c.qpos] = self.last_target_q
        work.qpos[:3] = self.root[:3] + (goal_center - self.center)
        work.qpos[3:7] = self.root[3:7]
        for _ in range(4):
            mujoco.mj_kinematics(model, work)
            mujoco.mj_comPos(model, work)
            for side, leg in enumerate(self.legs):
                site = self.feet[side]
                current = work.site_xmat[site].reshape(3, 3)
                angle_error = Rotation.from_matrix(self.foot_rotation[side] @ current.T).as_rotvec()
                difference = np.r_[feet_goal[side] - work.site_xpos[site], angle_error]
                mujoco.mj_jacSite(model, work, self.jac[:3], self.jac[3:], site)
                jac = self.jac[:, c.qvel[leg]].copy()
                jac[3:] *= 0.35
                difference[3:] *= 0.35
                change = np.linalg.solve(jac.T @ jac + 0.0015 * np.eye(len(leg)), jac.T @ difference)
                work.qpos[c.qpos[leg]] = np.clip(
                    work.qpos[c.qpos[leg]] + np.clip(change, -0.18, 0.18),
                    *self.package.soft_limits[leg].T,
                )
        target = work.qpos[c.qpos].copy()
        target_speed = np.clip((target - self.last_target_q) / CONTROL_DT, -3.0, 3.0)
        self.last_target_q = target

        positions = data.site_xpos[self.feet]
        height = center[2] - positions[:, 2].mean()
        pressure = center[:2] + height / -model.opt.gravity[2] * (-16.0 * error[:2] + 8.0 * velocity[:2])
        shares = np.ones(len(active))
        if len(active) == 2:
            line = positions[0, :2] - positions[1, :2]
            shares[0] = np.clip((pressure - positions[1, :2]) @ line / (line @ line), 0.02, 0.98)
            shares[1] = 1.0 - shares[0]
        mean_point = shares @ positions[active, :2]
        shift = self.heading @ np.clip(self.heading.T @ (pressure - mean_point), [-0.067, -0.017], [0.067, 0.017])
        force = np.array([0.0, 0.0, self.weight])
        torque = data.qfrc_bias[c.qvel].copy() - data.qfrc_passive[c.qvel]
        for side, share in zip(active, shares, strict=True):
            site = self.feet[side]
            contact_point = positions[side] + np.r_[shift, 0.0]
            mujoco.mj_jac(model, data, self.jac[:3], None, contact_point, model.site_bodyid[site])
            torque -= self.jac[:3, c.qvel].T @ (force * share)
        torque += 1.9 * self.package.kp * (target - data.qpos[c.qpos])
        torque += self.kd * (0.20 * target_speed - data.qvel[c.qvel])
        if self.swing_started is not None:
            site = self.feet[self.swing]
            mujoco.mj_jacSite(model, data, self.jac[:3], None, site)
            jac = self.jac[:3, c.qvel[self.legs[self.swing]]]
            swing_error = feet_goal[self.swing] - positions[self.swing]
            swing_speed = self.jac[:3] @ data.qvel
            if self.landing is None:
                swing_force = 450.0 * swing_error - 10.0 * swing_speed
            else:
                swing_force = np.r_[300.0 * swing_error[:2] - 10.0 * swing_speed[:2], 0.0]
            torque[self.legs[self.swing]] += jac.T @ swing_force
        if not np.isfinite(torque).all():
            raise RuntimeError("跨步力矩含非有限数值")
        return np.clip(torque, *self.package.torque_limits.T)
