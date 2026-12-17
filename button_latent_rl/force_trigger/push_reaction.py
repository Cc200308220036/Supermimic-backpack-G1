"""由右臂电机反馈估算沿墙面法向的推力。"""

import mujoco
import numpy as np
from env.task_state import Stage


class PushReaction:
    def __init__(self, model, pos, vel, hand, feet, arm_indices):
        self.model, self.data = model, mujoco.MjData(model)
        self.pos, self.vel = pos, vel
        self.arm = np.asarray(vel)[arm_indices]
        self.hand, self.feet = hand, feet
        self.J = np.empty((3, model.nv))
        self.mass_acc = np.empty(model.nv)
        self.previous = None

    def hand_front_x(self, normal):
        m, d = self.model, self.data
        center = d.geom_xpos[self.hand] - d.site_xpos[self.feet].mean(0)
        axis = d.geom_xmat[self.hand].reshape(3, 3)[:, 2]
        radius, half = m.geom_size[self.hand, :2]
        return float(normal @ center + radius + half * abs(normal @ axis))

    def estimate(self, q, dq, quat, gyro, interval, normal):
        m, d = self.model, self.data
        d.qpos[self.pos] = q
        d.qpos[3:7] = quat
        d.qvel[:3] = 0
        d.qvel[3:6] = gyro
        d.qvel[self.vel] = dq
        mujoco.mj_fwdPosition(m, d)
        feet_velocity = np.zeros(3)
        for foot in self.feet:
            mujoco.mj_jacSite(m, d, self.J, None, foot)
            feet_velocity += self.J @ d.qvel
        d.qvel[:3] = -0.5 * feet_velocity
        mujoco.mj_fwdVelocity(m, d)
        previous = self.previous
        self.previous = d.qvel.copy() if interval.mean is not None else None
        if previous is None or interval.mean is None:
            return None
        mujoco.mj_mulM(m, d, self.mass_acc, (d.qvel - previous) / interval.dt)
        residual = (
            interval.mean - (self.mass_acc + d.qfrc_bias - d.qfrc_passive)[self.arm]
        )
        body = m.geom_bodyid[self.hand]
        axis = d.geom_xmat[self.hand].reshape(3, 3)[:, 2]
        center = d.geom_xpos[self.hand]
        tip = (
            center
            + np.copysign(m.geom_size[self.hand, 1], (center - d.xpos[body]) @ axis)
            * axis
        )
        mujoco.mj_jac(m, d, self.J, None, tip, body)
        J = self.J[:, self.arm]
        return float(normal @ np.linalg.solve(J @ J.T + 1e-6 * np.eye(3), J @ residual))


def retract_reason(stage, age_s, force, hand_gap_m, cfg):
    if stage != Stage.PUSH:
        return None
    if force is None or not np.isfinite([force, hand_gap_m]).all():
        return "feedback_loss"
    if hand_gap_m <= cfg["max_gap_m"] and force >= cfg["stop_force_n"]:
        return "force"
    if age_s >= cfg["push_timeout_s"]:
        return "push_timeout"
    return None
