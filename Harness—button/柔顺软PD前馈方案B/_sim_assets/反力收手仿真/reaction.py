import numpy as np
import mujoco
from standing_handover_fixed.a483_reach import (
    KINEMATICS,
    RIGHT_ARM_JOINTS,
    right_hand_endpoint,
)
from standing_handover_fixed.observe_robot import NAMES


class PushReaction:
    """利用关节反馈和固定双脚近似，重建手端在按键坐标系中的外力。"""

    def __init__(self, yaw, dt):
        self.model = m = mujoco.MjModel.from_xml_path(str(KINEMATICS))
        self.data = mujoco.MjData(m)
        self.pos = np.array([m.joint(n).qposadr.item() for n in NAMES])
        self.vel = np.array([m.joint(n).dofadr.item() for n in NAMES])
        self.arm = self.vel[RIGHT_ARM_JOINTS]
        self.hand = m.geom("right_hand_collision").id
        self.feet = [m.site(f"{side}_foot").id for side in ("left", "right")]
        self.J = np.empty((3, m.nv))
        self.mass_acc = np.empty(m.nv)
        self.prev = None
        self.dt = dt
        self.forward = np.array([np.cos(yaw), np.sin(yaw), 0.0])

    def estimate(self, state, orientation, gyro):
        m, d = self.model, self.data
        d.qpos[self.pos] = state[:, 0]
        mujoco.mju_mat2Quat(d.qpos[3:7], orientation.ravel())
        d.qvel[:3] = 0
        d.qvel[3:6] = gyro
        d.qvel[self.vel] = state[:, 1]
        mujoco.mj_fwdPosition(m, d)
        feet_velocity = np.zeros(3)
        for foot in self.feet:
            mujoco.mj_jacSite(m, d, self.J, None, foot)
            feet_velocity += self.J @ d.qvel
        d.qvel[:3] = -0.5 * feet_velocity
        mujoco.mj_fwdVelocity(m, d)
        acc = np.zeros(m.nv) if self.prev is None else (d.qvel - self.prev) / self.dt
        self.prev = d.qvel.copy()
        mujoco.mj_mulM(m, d, self.mass_acc, acc)
        residual = (
            state[RIGHT_ARM_JOINTS, 2]
            - (self.mass_acc + d.qfrc_bias - d.qfrc_passive)[self.arm]
        )
        tip = right_hand_endpoint(m, d, self.hand)
        mujoco.mj_jac(m, d, self.J, None, tip, m.geom_bodyid[self.hand])
        # 手端胶囊轴端处的轴向反力。切向负荷同时参加估计。
        J = self.J[:, self.arm]
        force = np.linalg.solve(J @ J.T + 1.0e-6 * np.eye(3), J @ residual)
        return float(self.forward @ force)
