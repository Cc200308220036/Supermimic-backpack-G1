"""宇树 G1 的双足几何与站立控制。"""

import sys

import numpy as np

import motion_deploy as deploy

# 部署环境与机上已有的 MuJoCo 环境使用相同的 Python 小版本。
try:
    import mujoco
except ModuleNotFoundError as error:
    if error.name != "mujoco":
        raise
    sys.path.append("/home/jeir/src/agent-harness/.pixi/envs/backpack/lib/python3.12/site-packages")
    import mujoco


ASSETS = deploy.HERE / "wall_assets"


class Geometry:
    def __init__(self, joints):
        self.model = model = mujoco.MjModel.from_xml_path(str(ASSETS / "g1_kinematics.xml"))
        self.names = joints.names
        self.qpos = np.array([model.joint(n).qposadr.item() for n in self.names])
        self.qvel = np.array([model.joint(n).dofadr.item() for n in self.names])
        self.soft_limits = np.column_stack([joints.lower, joints.upper])
        self.feet = [model.site(n + "_foot").id for n in ("left", "right")]
        self.soles = [i for i in range(model.ngeom) if "_foot" in model.geom(i).name]

    def measured(self, data, state, feet_at_start):
        # 双脚原地支撑。在惯性坐标中由足底高度与两足中点估算骨盆平移。
        data.qpos[:3] = 0
        data.qpos[3:7], data.qpos[self.qpos] = state.quaternion, state.q
        mujoco.mj_kinematics(self.model, data)
        center = data.site_xpos[self.feet, :2].mean(axis=0)
        soles = self.soles
        bottom = (data.geom_xpos[soles, 2] - self.model.geom_size[soles, 0]
                  - abs(data.geom_xmat[soles, 8]) * self.model.geom_size[soles, 1]).min()
        data.qpos[:2] = 0 if feet_at_start is None else feet_at_start - center
        data.qpos[2] = -bottom
        mujoco.mj_kinematics(self.model, data)
        return center


class StandingControl:
    """平地双足站立。根据质心相对双脚的位置和速度调整支撑力作用点。"""

    # 质心水平误差采用临界阻尼的二阶响应，角频率单位为弧度每秒。
    NATURAL_FREQUENCY_RAD_S = 3.0

    def __init__(self, geometry, joints):
        self.geometry = geometry
        model = geometry.model
        self.data = mujoco.MjData(model)
        self.reference_data = mujoco.MjData(model)
        self.center_jacobian = np.empty((3, model.nv))
        self.velocity = np.zeros(model.nv)
        self.pelvis = model.body("pelvis").id
        self.weight = -model.body_subtreemass[self.pelvis] * model.opt.gravity[2]
        self.force_jacobian = np.empty((3, model.nv))
        self.kp, self.kd = joints.kp, joints.kd
        self.waist = np.array([i for i, name in enumerate(joints.names) if name.startswith("waist_")], dtype=int)
        self.reference_q = None
        self.reference_rotation = None
        self.reference_center = None

    def nominal_center(self, reference_q, reference_rotation):
        if not (np.array_equal(self.reference_q, reference_q)
                and np.array_equal(self.reference_rotation, reference_rotation)):
            g, ref = self.geometry, self.reference_data
            mujoco.mju_mat2Quat(ref.qpos[3:7], np.ascontiguousarray(reference_rotation).ravel())
            ref.qpos[g.qpos] = reference_q
            mujoco.mj_kinematics(g.model, ref)
            mujoco.mj_comPos(g.model, ref)
            self.reference_q = reference_q.copy()
            self.reference_rotation = reference_rotation.copy()
            self.reference_center = ref.subtree_com[self.pelvis, :2] - ref.site_xpos[g.feet, :2].mean(axis=0)
        return self.reference_center

    def target(self, state, reference_q, reference_rotation, gain_scale, *, waist_damping=0.0):
        g, data = self.geometry, self.data
        data.qpos[3:7], data.qpos[g.qpos] = state.quaternion, state.q
        # 速度在此计算中取零，电机控制器另行提供关节阻尼。
        mujoco.mj_kinematics(g.model, data)
        mujoco.mj_comPos(g.model, data)
        mujoco.mj_comVel(g.model, data)
        mujoco.mj_rne(g.model, data, 0, data.qfrc_bias)
        feet = data.site_xpos[g.feet]
        center = data.subtree_com[self.pelvis, :2]
        nominal = self.nominal_center(reference_q, reference_rotation)
        error = center - feet[:, :2].mean(axis=0) - nominal
        mujoco.mj_jacSubtreeCom(g.model, data, self.center_jacobian, self.pelvis)
        for site in g.feet:
            mujoco.mj_jacSite(g.model, data, self.force_jacobian, None, site)
            self.center_jacobian -= 0.5 * self.force_jacobian
        self.velocity[3:6], self.velocity[g.qvel] = state.gyro, state.dq
        velocity = self.center_jacobian[:2] @ self.velocity
        height = data.subtree_com[self.pelvis, 2] - feet[:, 2].mean()
        frequency = self.NATURAL_FREQUENCY_RAD_S
        # 线性倒立摆模型：压力中心相对质心的偏移产生水平恢复加速度。
        pressure_center = center + height / -g.model.opt.gravity[2] * (
            frequency**2 * error + 2 * frequency * velocity
        )
        line = feet[0, :2] - feet[1, :2]
        span_squared = line @ line
        if span_squared < 1e-6:
            raise ValueError("当前双足位置无法确定支撑力分配")
        left_share = np.clip((pressure_center - feet[1, :2]) @ line / span_squared, 0.0, 1.0)
        # 沿双脚连线的分量由两脚分担的重量实现，其余分量由足底作用点实现。
        shift = pressure_center - (feet[1, :2] + left_share * line)
        torque = data.qfrc_bias[g.qvel].copy()
        for site, position, share in zip(g.feet, feet, (left_share, 1.0 - left_share)):
            point = position.copy()
            # 足底中心线两侧的这块矩形位于 G1 足底碰撞几何内，长、宽单位为米。
            axes = data.site_xmat[site].reshape(3, 3)[:, :2]
            local_shift = axes[:2].T @ shift
            point += axes @ np.clip(local_shift, [-0.08, -0.015], [0.08, 0.015])
            mujoco.mj_jac(g.model, data, self.force_jacobian, None, point, g.model.site_bodyid[site])
            torque -= self.force_jacobian[2, g.qvel] * (self.weight * share)
        torque[self.waist] -= waist_damping * gain_scale * self.kd[self.waist] * state.dq[self.waist]
        return reference_q + torque / (self.kp * gain_scale)
