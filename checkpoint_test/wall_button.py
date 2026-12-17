"""定点墙面按键。单独运行本文件只在内存中预演。"""

import argparse
from dataclasses import dataclass
import json
import os
import sys
from threading import Lock, Thread

import numpy as np

import motion_deploy as deploy

from g1_kinematics import ASSETS, Geometry, mujoco


PATHS = {"低位": ASSETS / "low_button_under_push_001__A485.npz",
         "中位": ASSETS / "mid_button_push_002__A484.npz", "高位": deploy.HIGH_REFERENCE}
TARGET_XY = (0.4562, -0.0564)
DT = deploy.PERIOD


def checked_point(x, y, z):
    if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating))
           for v in (x, y, z)):
        raise ValueError("三个坐标分量应为数值，单位为米")
    point = np.array([x, y, z], dtype=float)
    if not np.isfinite(point).all():
        raise ValueError("骨盆坐标应为有限数值")
    return point


def describe_target(point):
    x, y, z = point
    return f"目标按钮（pelvis 坐标系，米） x={x}, y={y}, z={z}"


@dataclass
class Clip:
    pose: np.ndarray
    rotations: np.ndarray
    joints: np.ndarray

    @classmethod
    def load(cls, path, names, low):
        with np.load(path, allow_pickle=False) as a:
            if a["joint_names"].tolist() != names or a["fps"].item() != round(1/DT):
                raise ValueError(f"参考动作与部署配置不符 {path.name}")
            pose = np.column_stack([a["root_pos_w"], a["root_quat_w"], a["joint_pos"]])
            joints = np.column_stack([a["joint_pos"], a["joint_vel"]])
        if (pose.shape != (len(joints), 36) or joints.shape[1:] != (58,)
                or not len(joints) or not np.isfinite(np.c_[pose, joints]).all()):
            raise ValueError(f"参考动作数据异常 {path.name}")
        rot = np.stack([deploy.motion.rotation(q) for q in pose[:, 3:7]])
        if low:
            # 仿真中半蹲示范先旋转到正对墙面的方向。
            angle = -np.arctan2(rot[0, 1, 0], rot[0, 0, 0])
            turn = rotation_z(angle)
            pose[:, :3] = pose[:, :3] @ turn.T
            rot = turn @ rot
            for row, matrix in zip(pose, rot):
                quat = np.empty(4)
                mujoco.mju_mat2Quat(quat, matrix.ravel())
                row[3:7] = quat
        return cls(pose, rot, joints)

    offsets = np.arange(deploy.NUM_GOAL_FRAMES) * deploy.GOAL_STRIDE


def rotation_z(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])


class Reach:
    """按测得的键面位置修改右臂未来参考帧。运动学计算使用独立的机器人状态。"""

    def __init__(self, c, ref):
        squatting = np.min(ref.pose[:, 2]) < ref.pose[0, 2] - .25
        self.c, self.ref = c, ref
        self.standing = deploy.StandingPose(ref.joints[0, :29].copy(), ref.pose[0, 3:7].copy())
        self.d = mujoco.MjData(c.model)
        self.arm = np.array([i for i, name in enumerate(c.names)
                             if name.startswith(("right_shoulder", "right_elbow", "right_wrist"))])
        self.arm_qpos = c.qpos[self.arm]
        self.arm_qvel = c.qvel[self.arm]
        self.arm_limits = c.soft_limits[self.arm].T
        self.damping_matrix = .003 * np.eye(3)
        self.hand = c.model.geom("right_hand_collision").id
        self.body = c.model.geom_bodyid[self.hand]
        self.jac = np.empty((3, c.model.nv))
        self.tips = []
        body_front = -np.inf
        geoms = [g for g in range(c.model.ngeom) if c.model.geom_contype[g] and g != self.hand]
        for pose in ref.pose:
            self.d.qpos[:7], self.d.qpos[c.qpos] = pose[:7], pose[7:]
            self.tips.append(self.tip())
            if squatting:
                for geom in geoms:
                    size = c.model.geom_size[geom]
                    direction = self.d.geom_xmat[geom].reshape(3, 3)[0]
                    kind = c.model.geom_type[geom]
                    if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
                        extent = size[0] + size[1]*abs(direction[2])
                    elif kind == mujoco.mjtGeom.mjGEOM_BOX:
                        extent = abs(direction) @ size
                    elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
                        extent = size[0]
                    else:
                        extent = c.model.geom_rbound[geom]
                    body_front = max(body_front, self.d.geom_xpos[geom, 0]+extent-ref.pose[0, 0])
        self.tips = np.asarray(self.tips)
        self.max_tilt = np.arccos(np.clip(ref.rotations[:, 2, 2].min(), -1., 1.))
        self.peak = int(np.argmax(self.tips[:, 0]))
        self.weights = self.weight(np.arange(len(ref.pose)))
        self.height = self.tips[self.peak, 2]
        self.hand_y = float(self.tips[self.peak, 1] - ref.pose[0, 1])
        self.stand_off = float(self.tips[self.peak, 0] - ref.pose[0, 0]
                               + c.model.geom_size[self.hand, 0] - .020)
        if squatting:
            # 给整段身体碰撞形状留 4 厘米墙面间隔，并扣除键面凸出距离。
            self.stand_off = float(body_front + .04 - .060)
        self.min_x, self.max_x = self.stand_off - .12, self.stand_off + .08
        self.start_joints = None
        self.joint_correction = np.zeros(29)
        self.rotation_correction = np.eye(3)
        self.bias = np.zeros(3)

    def begin(self, data):
        self.start_joints = data.qpos[self.c.qpos].copy()

    def tip(self):
        mujoco.mj_kinematics(self.c.model, self.d)
        axis = self.d.geom_xmat[self.hand].reshape(3, 3)[:, 2]
        length = self.c.model.geom_size[self.hand, 1]
        return self.d.geom_xpos[self.hand] + axis*np.sign(axis[0])*length

    def weight(self, frames):
        # 伸手和收手各用约一秒平滑过渡，中间短暂停留。
        blend = np.clip(1 - np.maximum(0., np.abs(frames-self.peak)-12)/48, 0, 1)
        return blend**2 * (3-2*blend)

    def solution(self, frame, target, bias):
        ref, c, d = self.ref, self.c, self.d
        w = self.weights[frame]
        if w == 0:
            return ref.pose[frame, 7:][self.arm]
        d.qpos[:3] = ref.pose[frame, :3]
        d.qpos[c.qpos] = np.clip(ref.pose[frame, 7:] + self.joint_correction, *c.soft_limits.T)
        matrix = self.rotation_correction @ ref.rotations[frame]
        mujoco.mju_mat2Quat(d.qpos[3:7], matrix.ravel())
        address = self.arm_qpos
        desired = (1-w)*self.tips[frame] + w*(target + bias)
        for _ in range(7):
            tip = self.tip()
            mujoco.mj_comPos(c.model, d)
            mujoco.mj_jac(c.model, d, self.jac, None, tip, self.body)
            j = self.jac[:, self.arm_qvel]
            delta = j.T @ np.linalg.solve(j@j.T + self.damping_matrix, desired-tip)
            d.qpos[address] = np.clip(d.qpos[address] + np.clip(delta, -.22, .22), *self.arm_limits)
        return d.qpos[address].copy()

    def goal(self, data, frame, observed, normal, *, align_first=False):
        ref, c = self.ref, self.c
        rot = rotation_z(np.arctan2(normal[1], normal[0]))
        self.joint_correction = data.qpos[c.qpos] - ref.pose[frame, 7:]
        self.rotation_correction = rot.T @ deploy.motion.rotation(data.qpos[3:7]) @ ref.rotations[frame].T
        # 预测参考窗口内的骨盆运动，并用本帧实测骨盆修正整个窗口。
        desired = ref.pose[frame, :3] + (observed - data.qpos[:3]) @ rot
        desired[0] += .020 - c.model.geom_size[self.hand, 0]
        # 接近键面时，以实际手端误差补偿动作跟踪误差。
        weight = self.weights[frame]
        if align_first or weight > .95:
            ax = data.geom_xmat[self.hand].reshape(3, 3)[:, 2]
            tip = data.geom_xpos[self.hand] + ax*np.sign(ax[:2]@normal)*c.model.geom_size[self.hand, 1]
            measured = ref.pose[frame, :3] + (tip - data.qpos[:3]) @ rot
            if align_first:
                # 横向或高度尚有偏差时在键面前留出空间，避免手沿墙面滑动。
                side_error = np.linalg.norm((desired-measured)[1:])
                clearance = .09 * np.clip((side_error-.02)/.04, 0., 1.)
                desired[0] -= clearance
            if weight > (.75 if align_first else .95):
                self.bias = np.clip(self.bias + .05*(desired-measured), -.075, .075)
        idx = np.minimum(frame+ref.offsets, len(ref.pose)-1)
        joints = ref.joints[idx].copy()
        for i, ix in enumerate(idx):
            if self.weights[ix] == 0:
                continue
            q = self.solution(ix, desired, self.bias)
            q1 = self.solution(min(ix+1, len(ref.pose)-1), desired, self.bias)
            joints[i, self.arm] = q
            joints[i, 29+self.arm] = np.clip((q1-q)/DT, -8, 8)
        if self.start_joints is not None:
            # 用半秒多的连续参考连接实际停步姿态和示范首帧。
            phase = np.clip(idx / 30., 0., 1.)
            blend = phase**2 * (3 - 2*phase)
            rate = 6*phase*(1-phase) / (30*DT)
            delta = self.start_joints - ref.joints[0, :29]
            joints[:, :29] += (1-blend[:, None])*delta
            joints[:, 29:] -= rate[:, None]*delta
        relative = (deploy.motion.rotation(data.qpos[3:7]).T @ rot @ ref.rotations[idx])[..., :2]
        return np.r_[joints.ravel(), relative.ravel()].astype(np.float32)


@dataclass(frozen=True)
class LocatedTarget:
    point: np.ndarray
    heading: np.ndarray
    feet_at_start: np.ndarray


class PressReference:
    def __init__(self, reach, data, target):
        self.reach, self.data = reach, data
        self.target = target
        self.joints = reach.ref.joints
        reach.bias.fill(0)

    def goal(self, frame, base, state):
        target = self.target
        self.reach.c.measured(self.data, state, target.feet_at_start)
        if frame == 0:
            self.reach.begin(self.data)
        return self.reach.goal(self.data, frame, target.point, target.heading[:2, 0], align_first=True)


class WallButtons:
    def __init__(self, joints, initial_target=None, *, wall_yaw=None):
        self.initial_target = None if initial_target is None else checked_point(*initial_target)
        self.startup_target = None
        self.wall_yaw = wall_yaw
        if self.initial_target is not None:
            print(describe_target(self.initial_target), flush=True)
        self.geometry = Geometry(joints)
        self.data = mujoco.MjData(self.geometry.model)
        self.reaches = {name: Reach(self.geometry, Clip.load(path, joints.names, name == "低位"))
                        for name, path in PATHS.items()}
        self.arm = self.reaches["高位"].arm
        self.lock = Lock()
        self.accepting = False
        self.pending = None

    def listen(self, standing):
        with self.lock:
            self.accepting = standing
            self.pending = None
            if standing:
                self.pending = self.startup_target if self.startup_target is not None else self.initial_target
                self.startup_target = self.initial_target = None
            has_target = self.pending is not None
        if standing:
            print("已进入站姿，已载入启动目标，触发时检查可达性" if has_target else
                  "已进入站姿，请提交骨盆坐标 [x,y,z]，再触发动作键", flush=True)

    def set_target(self, x, y, z):
        """接收站稳后的 pelvis 局部坐标，前、左、上为正，单位米。一次动作使用一次坐标。"""
        with self.lock:
            self.pending = None
            point = checked_point(x, y, z)
            if not self.accepting:
                raise ValueError("请在进入站姿后提交坐标")
            self.pending = point

    def read_stdin(self):
        def receive(stream):
            for line in stream:
                try:
                    values = json.loads(line)
                    if not isinstance(values, list) or len(values) != 3:
                        raise ValueError("每行应为三个数值组成的数组")
                    self.set_target(*values)
                    print(describe_target(values), flush=True)
                except (ValueError, OverflowError) as error:
                    with self.lock:
                        self.pending = None
                    print(f"目标已清除，{error}", flush=True)
        # 独立文件对象让解释器退出时可以正常回收主线程的标准输入。
        stream = os.fdopen(os.dup(sys.stdin.fileno()), encoding="utf-8", errors="replace")
        Thread(target=receive, args=(stream,), name="wall-vision", daemon=True).start()

    def nearest(self, height):
        return min(self.reaches.items(), key=lambda item: abs(item[1].height-height))

    def check_reachable(self, point, name, reach):
        x, y = point[:2]
        min_y, max_y = reach.hand_y - .15, reach.hand_y + .15
        if not (reach.min_x <= x <= reach.max_x and min_y <= y <= max_y):
            raise ValueError(
                f"{name}目标超出当前站位。换算后键面 x={x:.3f}、y={y:.3f} 米，"
                f"示范水平范围 x=[{reach.min_x:.3f}, {reach.max_x:.3f}]、y=[{min_y:.3f}, {max_y:.3f}] 米"
            )

        # 按当前示范骨盆轨迹，在伸手峰值检查采用关节限位后的可达误差。
        aim = point.copy()
        aim[:2] += reach.ref.pose[0, :2]
        aim[0] += .020 - self.geometry.model.geom_size[reach.hand, 0]
        reach.joint_correction.fill(0)
        reach.rotation_correction = np.eye(3)
        reach.solution(reach.peak, aim, np.zeros(3))
        error = np.linalg.norm(reach.tip() - aim)
        if error > .030:
            raise ValueError(f"手端与期望位置相差 {error:.3f} 米，超出仿真键帽半径")

    def locate(self, state, point):
        feet_at_start = self.geometry.measured(self.data, state, None)
        base = deploy.motion.rotation(state.quaternion)
        yaw = np.arctan2(base[1, 0], base[0, 0]) if self.wall_yaw is None else self.wall_yaw
        heading = rotation_z(yaw)
        world_point = self.data.qpos[:3] + base @ point
        return LocatedTarget(world_point, heading, feet_at_start)

    def point_in_wall_axes(self, target, state):
        self.geometry.measured(self.data, state, target.feet_at_start)
        point = target.point.copy()
        # 水平距离相对当前骨盆，垂直坐标使用离地高度。
        point[:2] -= self.data.qpos[:2]
        return target.heading.T @ point

    def startup_stand(self, state):
        with self.lock:
            self.accepting = False
            if self.startup_target is None:
                point = self.initial_target if self.initial_target is not None else self.pending
                if point is None:
                    return None
                self.startup_target = point if isinstance(point, LocatedTarget) else self.locate(state, point)
            name, reach = self.nearest(self.startup_target.point[2])
        print(f"进入{name}示范第 1 帧站姿（{PATHS[name].name}）", flush=True)
        return reach.standing

    def begin(self, state, limits=None, *, standing=None):
        with self.lock:
            point = self.pending
            if point is None:
                raise ValueError("请先提交一个键面中心")
            target = point if isinstance(point, LocatedTarget) else self.locate(state, point)
            name, reach = self.nearest(target.point[2])
            if standing is not None and (not np.array_equal(standing.q, reach.standing.q)
                                         or not np.isclose(abs(standing.quaternion @ reach.standing.quaternion), 1.)):
                raise ValueError(f"当前目标使用{name}示范，请先点按站姿键并等候站稳")
            self.pending = None
        upright_point = self.point_in_wall_axes(target, state)
        if upright_point[0] <= 0 or upright_point[2] <= 0:
            raise ValueError("换算后的键面中心应在机器人前方且高于地面")
        self.check_reachable(upright_point, name, reach)
        if limits is not None and reach.max_tilt > limits.max_tilt_rad:
            raise ValueError(f"{name}示范最大骨盆倾角 {np.rad2deg(reach.max_tilt):.1f} 度，"
                             f"现场设置为 {np.rad2deg(limits.max_tilt_rad):.1f} 度")
        print(f"采用{name}示范 {PATHS[name].name}，键面离地 {target.point[2]:.4f} 米", flush=True)
        return PressReference(reach, self.data, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xyz", nargs=3, type=float, metavar="坐标")
    parser.add_argument("--stand-reference", type=deploy.workspace_path,
                        default=deploy.HERE / "configs/standing_a480_first_frame.npz",
                        help="用于离线换算初始目标坐标的骨盆姿态")
    args = parser.parse_args()
    joints = deploy.JointControl.load()
    standing = deploy.StandingPose.load(args.stand_reference, joints.names)
    state = deploy.RobotState(0, 0, 0, standing.quaternion, np.zeros(3), standing.q,
                              np.zeros(29), np.zeros(29), 0)
    try:
        buttons = WallButtons(joints, args.xyz)
        buttons.listen(True)
        reference = buttons.begin(state)
    except ValueError as error:
        parser.exit(2, f"{error}\n")
    # 用示范中的关节与姿态作为合成观测，逐帧运行部署权重。
    policy = deploy.MotionPolicy(deploy.motion.load_inference(), joints)
    cap = deploy.LiveLimits.load(deploy.HERE / "configs/live_limits.a480.json").max_tilt_rad
    if reference.reach.max_tilt > cap:
        print("此示范倾角超出 A480 现场设置，仅作离线预演。")
    aligned = deploy.align_quats(reference.reach.ref.pose[:, 3:7], deploy.motion.rotation(state.quaternion))
    for frame, row in enumerate(reference.joints):
        state.q, state.dq, state.quaternion = row[:29], row[29:], aligned[frame]
        target = policy.target(state, reference, frame)
        policy.record_applied(target)
    print(f"离线预演完成，共 {len(reference.joints)} 帧，每帧输出 {len(target)} 个关节目标。")


if __name__ == "__main__":
    main()
