"""背包机器人、贴地墙和滑动键帽的并行物理场景。"""

from functools import partial

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp
from mjlab.scene import Scene
from mjlab.sim import Simulation
from supermimic.tasks.env_cfgs import gencoord_env_cfg

from .latent_decoder_action import ROOT, joint_rows, standing_pose

TRAVEL, TRIGGER, RELEASE, HOLD_S = 0.020, 0.006, 0.002, 0.040
STIFFNESS = 350.0


def distal_sign(model, hand):
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, model.geom_quat[hand])
    return float(np.sign(model.geom_pos[hand] @ rotation.reshape(3, 3)[:, 2]))


def hand_path_point(center, axis, normal, radius, half, distal):
    """沿法向取真实前缘，横向和高度始终跟随靠指尖的一端。"""
    cosine = (axis * normal).sum(-1)[..., None]
    tip = center + distal * half * axis
    return tip + (radius + half * (abs(cosine) - distal * cosine)) * normal


def add_wall_button(spec):
    wall = spec.worldbody.add_body(name="wall_frame", mocap=True, pos=[0.505, 0, 0.90])
    wall.add_geom(
        name="wall_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.045, 0.80, 0.90],
        contype=1,
        conaffinity=1,
    )
    frame = spec.worldbody.add_body(name="button_frame", mocap=True, pos=[0.40, 0, 0.9])
    frame.add_geom(
        name="button_mount",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        zaxis=[1, 0, 0],
        pos=[0.035, 0, 0],
        size=[0.024, 0.025, 0],
        contype=0,
        conaffinity=0,
    )
    cap = frame.add_body(name="button_cap", pos=[0.005, 0, 0])
    cap.add_joint(
        name="button_slide",
        type=mujoco.mjtJoint.mjJNT_SLIDE,
        axis=[1, 0, 0],
        limited=True,
        range=[0, TRAVEL],
        stiffness=STIFFNESS,
        damping=5.0,
    )
    cap.add_geom(
        name="button_cap",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        zaxis=[1, 0, 0],
        size=[0.03, 0.005, 0],
        mass=0.045,
        contype=1,
        conaffinity=1,
    )
    for key in spec.keys:
        key.qpos = [*key.qpos, 0.0]


def build_scene_model():
    cfg = gencoord_env_cfg()
    cfg.scene.sensors = ()
    xml = ROOT / "g1_backpack_mjlab/xmls/g1.xml"
    cfg.scene.entities["robot"].spec_fn = partial(mujoco.MjSpec.from_file, str(xml))
    cfg.scene.spec_fn = add_wall_button
    model = Scene(cfg.scene, "cpu").compile()
    cfg.sim.mujoco.timestep = 0.005
    cfg.sim.mujoco.iterations, cfg.sim.mujoco.ls_iterations = 30, 50
    cfg.sim.nconmax, cfg.sim.njmax = 48, 160
    cfg.sim.mujoco.apply(model)
    return model, cfg


def standing_qpos(m, pos):
    q, quat = standing_pose()
    d = mujoco.MjData(m)
    d.qpos[pos] = q
    mat = np.empty(9)
    mujoco.mju_quat2Mat(mat, quat.astype(float))
    # 保留站姿俯仰及侧倾，将朝向对齐世界 +X。
    yaw = np.arctan2(mat[3], mat[0])
    mujoco.mju_mulQuat(
        d.qpos[3:7],
        np.array([np.cos(yaw / 2), 0.0, 0.0, -np.sin(yaw / 2)]),
        quat.astype(float),
    )
    mujoco.mj_forward(m, d)
    feet = [
        m.geom(f"robot/{s}_foot{i}_collision").id
        for s in ("left", "right")
        for i in range(1, 8)
    ]
    bottom = (
        d.geom_xpos[feet, 2]
        - m.geom_size[feet, 0]
        - abs(d.geom_xmat[feet, 8]) * m.geom_size[feet, 1]
    )
    d.qpos[2] -= bottom.min()
    return d.qpos.copy()


class WallButtonScene:
    def __init__(self, worlds, device="cuda:0"):
        m, cfg = build_scene_model()
        self.model = m
        self.sim = Simulation(worlds, cfg.sim, model=m, device=device)
        self.data = self.sim.data
        rows = joint_rows()
        self.ctrl = [m.actuator(r["actuator_name"]).id for r in rows]
        joints = [m.joint("robot/" + r["joint_name"]).id for r in rows]
        self.pos, self.vel = (
            m.jnt_qposadr[joints].tolist(),
            m.jnt_dofadr[joints].tolist(),
        )
        np.testing.assert_array_equal(m.actuator_trnid[self.ctrl, 0], joints)
        np.testing.assert_allclose(
            m.actuator_gainprm[self.ctrl, 0], [r["kp_nm_per_rad"] for r in rows]
        )
        np.testing.assert_allclose(
            -m.actuator_biasprm[self.ctrl, 2], [r["kd_nm_s_per_rad"] for r in rows]
        )
        self.offset = torch.tensor(
            [r["nominal_action_offset_rad"] for r in rows], device=device
        )
        self.scale = torch.tensor([r["action_scale_rad"] for r in rows], device=device)
        self.button = m.body("button_frame").mocapid.item()
        self.wall = m.body("wall_frame").mocapid.item()
        self.slide = m.joint("button_slide").qposadr.item()
        self.hand_geom = m.geom("robot/right_hand_collision").id
        self.torso = m.body("robot/torso_link").id
        self.pelvis = m.body("robot/pelvis").id
        self.robot_geoms = torch.tensor(
            [m.geom(i).name.startswith("robot/") for i in range(m.ngeom)], device=device
        )
        names = [m.geom(i).name for i in range(m.ngeom)]
        self.foot_side = torch.tensor(
            [
                1
                if n.startswith("robot/left_foot")
                else 2
                if n.startswith("robot/right_foot")
                else 0
                for n in names
            ],
            device=device,
        )
        self.ground = torch.tensor(
            m.geom_type == mujoco.mjtGeom.mjGEOM_PLANE, device=device
        )
        self.contact_observer = None
        self.device = device

    def stand(self):
        m = self.model
        pose = standing_qpos(m, self.pos)
        self.sim.reset()
        self.data.qpos[:] = torch.as_tensor(pose, device=self.device)
        self.data.ctrl[:, self.ctrl] = torch.as_tensor(
            pose[self.pos], device=self.device
        ).float()
        self.sim.forward()

    def place(self, face, yaw, ids=slice(None), protrusion=0.060):
        """face 为世界坐标下键面中心，yaw 为指向墙内的法向偏角。"""
        normal = torch.stack((yaw.cos(), yaw.sin(), torch.zeros_like(yaw)), dim=-1)
        center = face + (0.045 + protrusion) * normal
        center[:, 2] = 0.90
        half = yaw / 2
        quat = torch.stack(
            (half.cos(), torch.zeros_like(yaw), torch.zeros_like(yaw), half.sin()),
            dim=-1,
        )
        for index, position in ((self.wall, center), (self.button, face)):
            self.data.mocap_pos[ids, index] = position
            self.data.mocap_quat[ids, index] = quat

    def sensor(self):
        d = self.data
        # 自由关节的角速度在本体系中；用当前积分后的四元数计算重力方向。
        w, x, y, z = d.qpos[:, 3:7].unbind(1)
        gravity = torch.stack(
            (2 * (w * y - x * z), -2 * (y * z + w * x), 2 * (x * x + y * y) - 1), dim=1
        )
        return torch.cat(
            (
                gravity,
                d.qvel[:, 3:6],
                d.qpos[:, self.pos] - self.offset,
                d.qvel[:, self.vel],
            ),
            dim=1,
        )

    def command(self, raw, hold=None):
        self.set_target(self.offset + raw * self.scale, hold)

    def set_target(self, target, hold=None):
        if hold is not None:
            target = torch.where(hold[:, None], self.data.ctrl[:, self.ctrl], target)
        self.data.ctrl[:, self.ctrl] = target

    def contact_forces(self, include_ground=False):
        """按世界累计右手碰键、其余机器人碰墙或碰键的法向力。"""
        d = self.sim.wp_data
        count = int(wp.to_torch(d.nacon)[0])
        out = torch.zeros(
            (self.sim.num_envs, 5 if include_ground else 2), device=self.device
        )
        if not count:
            return out
        if count > d.contact.geom.shape[0]:
            raise RuntimeError("物理接触数量超出已分配空间")
        pair = wp.to_torch(d.contact.geom)[:count].long()
        ids = torch.arange(count, device=self.device, dtype=torch.int32)
        force = wp.empty(count, dtype=wp.spatial_vector, device=self.device)
        mjw.contact_force(self.sim.wp_model, d, wp.from_torch(ids), False, force)
        normal = wp.to_torch(force)[:, 0]
        a, b = pair.unbind(1)
        cap, wall = self.model.geom("button_cap").id, self.model.geom("wall_geom").id
        hand = ((a == cap) & (b == self.hand_geom)) | (
            (b == cap) & (a == self.hand_geom)
        )
        bad = (
            (((a == wall) | (a == cap)) & self.robot_geoms[b])
            | (((b == wall) | (b == cap)) & self.robot_geoms[a])
        ) & ~hand
        world = wp.to_torch(d.contact.worldid)[:count].long()
        if self.contact_observer is not None:
            self.contact_observer(world, a, b, normal, bad)
        columns = [normal * hand, normal * bad]
        if include_ground:
            robot = torch.where(self.ground[a], b, a)
            floor_contact = (self.ground[a] | self.ground[b]) & self.robot_geoms[robot]
            side = self.foot_side[robot]
            columns.extend(
                normal * floor_contact * mask
                for mask in (
                    side == 1,
                    side == 2,
                    (side == 0) & (robot != self.hand_geom),
                )
            )
        out.index_add_(0, world, torch.stack(columns, dim=1))
        return out
