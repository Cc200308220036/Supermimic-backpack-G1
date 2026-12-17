"""用右臂逆运动学平移已标定的按压轨迹。"""

from pathlib import Path

import numpy as np

from .control import smoothstep
from .observe_robot import NAMES


KINEMATICS = Path(__file__).resolve().parents[2] / "checkpoint_test/wall_assets/g1_kinematics.xml"
# 84,000 轮原始 A483 在闭环仿真中通过按压的位置，坐标相对 A483 首帧骨盆。
CALIBRATED_TARGET_M = np.array([.602, .060, .341])
CALIBRATED_PRESS_FRAME = 103
MIDDLE_TCP_SITE = "right_middle_fingertip"
MAX_ERROR_M = 0.01
APPROACH_CLEARANCE_M = 0.085
RIGHT_ARM_JOINTS = np.array([
    i for i, name in enumerate(NAMES)
    if name.startswith(("right_shoulder", "right_elbow", "right_wrist"))
])


def right_hand_endpoint(model, data, hand):
    """读取完成运动学计算后的右手碰撞胶囊轴远端。"""
    axis = data.geom_xmat[hand].reshape(3, 3)[:, 2]
    center = data.geom_xpos[hand]
    body = model.geom_bodyid[hand]
    direction = np.dot(center - data.xpos[body], axis)
    return center + np.copysign(model.geom_size[hand, 1], direction) * axis


def retarget(clip, package, target, path, *, calibrated_target=CALIBRATED_TARGET_M,
             press_frame=CALIBRATED_PRESS_FRAME, press_offset=None, limit_approach=False,
             hold_frames=12, clearance_hold=None, ramp_frames=None, tcp_site=None):
    import mujoco

    target = np.asarray(target, dtype=float)
    if target.shape != (3,) or not np.isfinite(target).all() or target[0] <= 0:
        raise ValueError("请输入机器人前方的有限 XYZ 坐标，单位为米")
    if limit_approach and press_offset is None:
        raise ValueError("抬手前向距离修正需要提供按压补偿量")
    roots = clip.root_positions
    count = len(clip.original_joints)
    if roots is None or roots.shape != (count, 3) or not np.isfinite(roots).all():
        raise ValueError("坐标按键需要参考动作的完整骨盆位置")
    if not 1 < press_frame < count:
        raise ValueError("按压帧应位于动作首尾之间")
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    qpos = np.array([model.joint(name).qposadr.item() for name in NAMES])
    arm = RIGHT_ARM_JOINTS
    arm_dofs = [model.joint(NAMES[i]).dofadr.item() for i in arm]
    addresses = qpos[arm]
    lower, upper = package.soft_limits[arm].T
    hand = model.geom("right_hand_collision").id
    site = model.site(tcp_site).id if tcp_site is not None else None
    body = model.geom_bodyid[hand] if site is None else model.site_bodyid[site]
    jacobian = np.empty((3, model.nv))
    damping = .001 * np.eye(3)

    alignment = clip.heading_for(np.eye(3))
    roots = (roots - roots[0]) @ alignment.T
    rotations = alignment @ clip.orientations
    original = clip.original_joints[:, :len(NAMES)]
    reference = clip.original_joints.copy()
    frames = np.arange(len(original))
    peak = press_frame - 1
    available = np.where(frames <= peak, peak, count - 1 - peak)
    hold = np.minimum(hold_frames, available - 1)
    ramp_span = (32 if press_offset is None else 55) if ramp_frames is None else ramp_frames
    ramp = np.minimum(ramp_span, available - hold)
    weights = smoothstep(1 - np.maximum(np.abs(frames - peak) - hold, 0) / ramp)
    shift = target - calibrated_target
    clearance_span = 13 if clearance_hold is None else clearance_hold

    def set_pose(frame, joints):
        data.qpos[:3] = roots[frame]
        mujoco.mju_mat2Quat(data.qpos[3:7], rotations[frame].ravel())
        data.qpos[qpos] = joints

    def endpoint():
        mujoco.mj_kinematics(model, data)
        if site is not None:
            return data.site_xpos[site].copy()
        return right_hand_endpoint(model, data, hand)

    active = np.arange(count) if limit_approach else np.flatnonzero(weights)
    goals = {}
    for frame in active:
        set_pose(frame, original[frame])
        point = endpoint()
        if press_offset is None:
            displacement = shift
        else:
            # 先在键面前完成侧向及高度对准，再沿墙面法向伸手。
            clearance = APPROACH_CLEARANCE_M * smoothstep((abs(frame - peak) - clearance_span) / 22)
            displacement = target + press_offset - [clearance, 0, 0] - point
        goal = point + weights[frame] * displacement
        if limit_approach:
            # A482 抬手初段即向前摆动。全程留出键面前方空间，按压时再伸手。
            goal[0] = min(goal[0], target[0] + press_offset[0] - clearance)
            if frame in (0, count - 1) and goal[0] < point[0] - .0005:
                raise ValueError("键位过近，已侵入首尾站姿的手部空间")
        goals[frame] = goal
        for _ in range(16):
            point = endpoint()
            error = goal - point
            if np.linalg.norm(error) <= .0005:
                break
            mujoco.mj_comPos(model, data)
            mujoco.mj_jac(model, data, jacobian, None, point, body)
            j = jacobian[:, arm_dofs]
            delta = j.T @ np.linalg.solve(j @ j.T + damping, error)
            data.qpos[addresses] = np.clip(data.qpos[addresses] + np.clip(delta, -.12, .12), lower, upper)
        reference[frame, arm] = data.qpos[addresses]

    # 逐帧逆解可能在相邻帧选到差异较大的腕姿，平滑修正量并复核手端位置。
    correction = reference[:, arm] - original[:, arm]
    kernel = np.array([1, 4, 6, 4, 1]) / 16
    padded = np.pad(correction, ((2, 2), (0, 0)))
    filtered = np.stack([np.convolve(axis, kernel, mode="valid") for axis in padded.T], axis=1)
    reference[active[:, None], arm] = np.clip(original[active[:, None], arm] + filtered[active], lower, upper)
    errors = []
    for frame in np.flatnonzero(weights == 1):
        set_pose(frame, reference[frame, :len(NAMES)])
        errors.append(float(np.linalg.norm(goals[frame] - endpoint())))
    worst = max(errors)
    if worst > MAX_ERROR_M:
        raise ValueError(f"该 XYZ 的按压段手端误差 {worst*1000:.1f} 毫米，限值 {MAX_ERROR_M*1000:g} 毫米")
    correction = reference[:, arm] - original[:, arm]
    reference[:, len(NAMES) + arm] += np.gradient(correction, package.dt, axis=0)
    changed = np.convolve(weights, np.ones(3), mode="same")[:-1] > 0
    velocity = np.diff(reference[:, arm], axis=0) / package.dt
    if not limit_approach:
        velocity = velocity[changed]
    if np.abs(velocity).max() > package.motor.target_speed + 1e-4:
        raise ValueError("该 XYZ 生成的右臂参考速度超出现场限值")
    return reference, {"target_m": target.tolist(), "press_frame": press_frame,
                       "maximum_press_error_m": worst}
