"""在本机用采集的 G1 锁定站立数据验证交接。"""

import json
from pathlib import Path

import mujoco
from mjlab.scene import Scene
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from onnx.reference import ReferenceEvaluator

from deploy.run_motion import MotionController, rotation
from training.backpack_task import backpack_env_cfg

from .control import StandingReference, smoothstep
from .robot_standing import DRIVE_DT, StandingPackage, StandingPlan, predicted_torque
from .standing_sequence import HOLD_SECONDS, StandingSequence


ROOT = Path(__file__).resolve().parents[2]
BUNDLE = Path(__file__).with_name("assets") / "standing.npz"
CHECKPOINT = ROOT / "checkpoint_test/motion-10frames-round-076000"
NEUTRAL = ROOT / "checkpoint_test/configs/standing_neutral.npz"
LOCK_SECONDS = 1.0
TRANSFER_SECONDS = 1.4
TRANSITION_SECONDS = 7.0
INITIAL_SOLE_PENETRATION_M = .001


def leg_joint_indices(layout):
    return np.array(
        [
            i
            for i, name in enumerate(layout["joint_names"])
            if any(kind in name for kind in ("_hip_", "_knee_", "_ankle_"))
        ]
    )


def initialize(model, c, foot_geoms, fixture):
    data = mujoco.MjData(model)
    data.qpos[3:7] = fixture["pelvis_quaternion_wxyz"]
    data.qpos[c.qpos] = fixture["joint_position_rad"]
    data.qvel[c.qvel] = fixture["joint_velocity_rad_s"]
    mujoco.mj_forward(model, data)

    sole_heights = []
    for geom in foot_geoms:
        rot = data.geom_xmat[geom].reshape(3, 3)
        radius, length, height = model.geom_size[geom]
        kind = model.geom_type[geom]
        if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
            vertical_extent = radius + abs(rot[2, 2]) * length
        elif kind == mujoco.mjtGeom.mjGEOM_BOX:
            vertical_extent = abs(rot[2]) @ [radius, length, height]
        elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
            vertical_extent = radius
        else:
            raise ValueError(f"未知足底几何类型 {kind}")
        sole_heights.append(data.geom_xpos[geom, 2] - vertical_extent)
    data.qpos[2] -= min(sole_heights) + INITIAL_SOLE_PENETRATION_M
    mujoco.mj_forward(model, data)
    return data


class LockedSupport:
    """在仿真中重建采样时的双足支撑力矩。"""

    def __init__(self, c, data, feet, package):
        self.c = c
        self.feet = feet
        self.q = data.qpos[c.qpos].copy()
        self.nominal_com = data.subtree_com[c.anchor, :2] - data.site_xpos[feet, :2].mean(axis=0)
        self.kp, self.kd = package.kp, package.kd
        self.weight = -c.model.opt.gravity[2] * c.model.body_subtreemass[c.anchor]
        self.jacobian = np.zeros((3, c.model.nv))
        self.foot_jacobian = np.zeros_like(self.jacobian)

    def torque(self, data):
        c, model, feet = self.c, self.c.model, self.feet
        positions = data.site_xpos[feet]
        center = data.subtree_com[c.anchor, :2]
        error = center - positions[:, :2].mean(axis=0) - self.nominal_com
        mujoco.mj_jacSubtreeCom(model, data, self.jacobian, c.anchor)
        for site in feet:
            mujoco.mj_jacSite(model, data, self.foot_jacobian, None, site)
            self.jacobian -= self.foot_jacobian / 2.0
        speed = self.jacobian[:2] @ data.qvel
        height = data.subtree_com[c.anchor, 2] - positions[:, 2].mean()
        pressure = center + height / -model.opt.gravity[2] * (9.0 * error + 6.0 * speed)
        line = positions[0, :2] - positions[1, :2]
        left = np.clip((pressure - positions[1, :2]) @ line / (line @ line), 0.05, 0.95)
        shift = pressure - (positions[1, :2] + left * line)
        torque = data.qfrc_bias[c.qvel].copy()
        for site, pos, share in zip(feet, positions, (left, 1.0 - left)):
            axes = data.site_xmat[site].reshape(3, 3)[:, :2]
            shift_within_sole = axes @ np.clip(
                axes[:2].T @ shift, [-0.08, -0.015], [0.08, 0.015]
            )
            mujoco.mj_jac(
                model, data, self.foot_jacobian, None, pos + shift_within_sole, model.site_bodyid[site]
            )
            torque -= self.foot_jacobian[2, c.qvel] * self.weight * share
        return torque + self.kp * (self.q - data.qpos[c.qpos]) - self.kd * data.qvel[c.qvel]


def standing_reference(
    c, data, feet, measured_yaw, target_q, target_euler, motion_start, move_steps, dt
):
    model = c.model
    work = mujoco.MjData(model)
    foot_pos = data.site_xpos[feet].copy()
    foot_rotation = data.site_xmat[feet].reshape(2, 3, 3).copy()
    start_q = data.qpos[c.qpos].copy()
    start_euler = Rotation.from_quat(data.qpos[3:7], scalar_first=True).as_euler("xyz")
    start_euler[2] = measured_yaw
    target_euler = target_euler.copy()
    target_euler[2] = measured_yaw
    legs = leg_joint_indices(c.layout)
    leg_qpos = c.qpos[legs]
    lower, upper = c.soft_limits[legs].T
    bounds = (np.r_[[-np.inf] * 3, lower], np.r_[[np.inf] * 3, upper])
    seed = np.r_[data.qpos[:3], start_q[legs]]

    q, rotations = [], []
    for phase in smoothstep(np.linspace(0.0, 1.0, move_steps + 1)):
        nominal_q = start_q + phase * (target_q - start_q)
        attitude = Rotation.from_euler(
            "xyz", start_euler + phase * (target_euler - start_euler)
        )
        work.qpos[c.qpos] = nominal_q
        work.qpos[3:7] = attitude.as_quat(scalar_first=True)

        def foot_error(candidate):
            work.qpos[:3] = candidate[:3]
            work.qpos[leg_qpos] = candidate[3:]
            mujoco.mj_kinematics(model, work)
            pos_error = (work.site_xpos[feet] - foot_pos).ravel()
            relative = foot_rotation.transpose(0, 2, 1) @ work.site_xmat[feet].reshape(
                2, 3, 3
            )
            angle_error = Rotation.from_matrix(relative).as_rotvec().ravel()
            return np.r_[
                pos_error, 0.12 * angle_error, 0.02 * (candidate[3:] - nominal_q[legs])
            ]

        fit = least_squares(foot_error, seed, bounds=bounds, max_nfev=24)
        if not fit.success or np.max(np.abs(fit.fun[:6])) > 0.005:
            raise RuntimeError("参考站姿无法在当前双脚位置构造")
        seed = fit.x
        nominal_q[legs] = seed[3:]
        q.append(nominal_q)
        rotations.append(attitude.as_matrix())

    q = np.concatenate((np.repeat([q[0]], motion_start, axis=0), q))
    dq = np.gradient(q, dt, axis=0)
    dq[-1] = 0.0
    rotations = np.concatenate(
        (np.repeat([rotations[0]], motion_start, axis=0), rotations)
    )
    return StandingReference(q, dq, rotations)


class StandingResults:
    def __init__(self, feet, data):
        self.initial_feet = data.site_xpos[feet, :2].copy()
        self.peak_foot_travel = 0.0
        self.lowest_support = np.inf
        self.peak_unloaded_run = 0
        self.unloaded_run = 0
        self.wrench = np.empty(6)

    def record_contacts(self, c, data, feet):
        support = np.zeros(2)
        for i, contact in enumerate(data.contact):
            if contact.geom1 in c.ground_geoms:
                other = contact.geom2
            elif contact.geom2 in c.ground_geoms:
                other = contact.geom1
            else:
                continue
            for side, geoms in enumerate(c.foot_geoms):
                if other in geoms:
                    mujoco.mj_contactForce(c.model, data, i, self.wrench)
                    support[side] += self.wrench[0]
                    break
            else:
                raise RuntimeError(f"双脚以外的部位接地，仿真时间 {data.time:.3f} 秒")
        self.lowest_support = min(self.lowest_support, support.min())
        self.unloaded_run = self.unloaded_run + 1 if support.min() < 5 else 0
        self.peak_unloaded_run = max(self.peak_unloaded_run, self.unloaded_run)
        self.peak_foot_travel = max(
            self.peak_foot_travel,
            np.linalg.norm(data.site_xpos[feet, :2] - self.initial_feet, axis=1).max(),
        )


def build_scene(spec_fn=None):
    package = StandingPackage(BUNDLE)
    package.session = ReferenceEvaluator(str(CHECKPOINT / "policy_motion.onnx"))
    with np.load(BUNDLE, allow_pickle=False) as bundle:
        official = bundle["captured_command"].copy()
        fixture = dict(
            joint_position_rad=bundle["captured_q"],
            joint_velocity_rad_s=np.zeros(len(official)),
            pelvis_quaternion_wxyz=bundle["captured_quat"],
        )
    config = json.loads((CHECKPOINT / "configuration.json").read_text())
    layout = config["layout"]
    control_path = ROOT / "checkpoint_test/configs/robot/g1_backpack_control_contract.json"
    control = json.loads(control_path.read_text())
    names = layout["joint_names"]
    np.testing.assert_array_equal([row["joint_name"] for row in control["joints"]], names)
    env = backpack_env_cfg(ROOT / "g1_backpack_mjlab/xmls/g1.xml")
    if spec_fn is not None:
        env.scene.spec_fn = spec_fn
    model = Scene(env.scene, "cpu").compile()
    env.sim.mujoco.apply(model)
    for key, value in config["config"]["mujoco_solver"].items():
        setattr(model.opt, key, value)
    model.opt.timestep = DRIVE_DT
    np.testing.assert_allclose(round(package.dt / DRIVE_DT) * DRIVE_DT, package.dt)
    c = MotionController(
        ROOT,
        dict(
            layout=layout,
            control=control,
            encoder_bias_rad=np.zeros(len(names)),
            default_joint_position_rad=layout["action_offset"],
            default_joint_velocity_rad_s=np.zeros(len(names)),
        ),
        model,
        None,
    )
    for index, name in enumerate(names):
        joint = model.joint(f"robot/{name}")
        if (
            joint.qposadr.item(),
            joint.dofadr.item(),
            model.actuator_trnid[c.ctrl[index], 0],
        ) != (c.qpos[index], c.qvel[index], joint.id):
            raise ValueError(f"仿真关节映射与训练配置不一致 {name}")

    # 保留执行器的物理力矩限制，按机上位置、速度、增益和前馈字段直接计算驱动力矩。
    np.testing.assert_array_equal(model.actuator_gear[c.ctrl, 0], 1.0)
    model.actuator_gainprm[c.ctrl, 0] = 1.0
    model.actuator_biasprm[c.ctrl] = 0.0
    model.actuator_ctrllimited[c.ctrl] = False
    feet = [model.site(f"robot/{side}_foot").id for side in ("left", "right")]
    data = initialize(model, c, c.foot_geoms[0] | c.foot_geoms[1], fixture)
    return package, c, feet, data, official


def lock_stance(package, c, feet, data, official):
    model = c.model
    support = LockedSupport(c, data, feet, package)
    official[:, 0] = support.q
    official[:, 1] = 0
    official[:, 2:4] = np.column_stack((package.kp, package.kd))

    for _ in range(round(LOCK_SECONDS / package.dt)):
        state = joint_feedback(c, data, official[:, 5])
        official[:, 4] += support.torque(data) - predicted_torque(official, state)
        drive_frame(package, c, data, official)

    state = joint_feedback(c, data, official[:, 5])
    if max(np.max(np.abs(state[:, 1])), np.linalg.norm(data.sensor(c.gyro).data)) > 0.15:
        raise RuntimeError("仿真中的起始站姿尚未稳定")
    plan = StandingPlan(package, official, state, rotation(data.qpos[3:7]))
    return StandingSequence(plan)


def joint_feedback(c, data, mode):
    return np.column_stack((data.qpos[c.qpos], data.qvel[c.qvel], data.actuator_force[c.ctrl], mode))


def drive_frame(package, c, data, command, on_step=None):
    substeps = round(package.dt / DRIVE_DT)
    for _ in range(substeps):
        drive_step(package, c, data, command)
        if on_step is not None:
            on_step()
    mujoco.mj_forward(c.model, data)


def drive_step(package, c, data, command):
    state = joint_feedback(c, data, command[:, 5])
    package.validate_frame(command, state)
    data.ctrl[c.ctrl] = predicted_torque(command, state)
    mujoco.mj_step(c.model, data)


def run():
    package, c, feet, data, official = build_scene()
    sequence = lock_stance(package, c, feet, data, official)
    plan = sequence.plan
    results = StandingResults(feet, data)

    def record_contacts():
        results.record_contacts(c, data, feet)

    state = joint_feedback(c, data, official[:, 5])
    first = plan.command(0, state, rotation(data.qpos[3:7]), data.sensor(c.gyro).data)
    np.testing.assert_array_equal(first, official)
    np.testing.assert_array_equal(predicted_torque(first, state), predicted_torque(official, state))
    print("交接首帧与仿真中的官方锁定指令逐项一致", flush=True)
    drive_frame(package, c, data, first, record_contacts)
    for _ in range(round((HOLD_SECONDS + 10) / package.dt)):
        state = joint_feedback(c, data, official[:, 5])
        base = rotation(data.qpos[3:7])
        gyro = data.sensor(c.gyro).data
        kinematics = package.geometry.separation(state[:, 0], base)
        metrics = sequence.update(
            state, base, gyro, round(data.time * 1e9), foot_separation=kinematics[0]
        )
        if sequence.restore_started_ns is not None:
            raise RuntimeError(f"仿真在 {data.time:.2f} 秒触发原站姿恢复，{metrics}")
        command = plan.command(sequence.step, state, base, gyro, foot_kinematics=kinematics)
        drive_frame(package, c, data, command, record_contacts)
        if sequence.hold_result is not None:
            break

    print(
        f"单脚最小法向支撑力 {results.lowest_support:.1f} 牛，"
        f"足端最大水平位移 {1000 * results.peak_foot_travel:.1f} 毫米",
        flush=True,
    )
    if sequence.hold_result is None:
        raise RuntimeError(f"原站姿未连续满足 60 秒，结束状态 {metrics}")
    if results.peak_foot_travel > 0.03 or results.peak_unloaded_run * DRIVE_DT > 0.05:
        raise RuntimeError("站立期间的足端位移或离地时间超出仿真范围")
    result = sequence.hold_result
    print(
        f"无吊架独立保持原站姿 {result['continuous_standing_s']:.2f} 秒，"
        f"最大关节角误差 {result['joint_error_deg']:.2f} 度，"
        f"最大骨盆倾角误差 {result['tilt_error_deg']:.2f} 度，"
        f"最大关节速度 {result['joint_speed_rad_s']:.3f} 弧度/秒",
        flush=True,
    )


if __name__ == "__main__":
    run()
