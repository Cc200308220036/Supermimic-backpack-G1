"""用部署端的遥控和站立代码驱动本地 G1 物理模型。"""

from dataclasses import replace
import json

import numpy as np
from evaluation import wall_buttons as simulation

import motion_deploy as deploy
from motion_sequence import Buttons, MotionSequence, Phase, STANDING_POSE_ERROR_RAD, STANDING_REFERENCE
from wall_button import PATHS, TARGET_XY, WallButtons, checked_point, mujoco


DEFAULT_Z = 0.5498


class StandingSimulation:
    def __init__(self, model_path=deploy.motion.MODEL_PATH):
        simulation.use_official_sources()
        # 墙属于世界坐标系。按钮轴座只在初始化时沿墙面摆放。
        self.controller, _, _, self.substeps = simulation.setup(
            lambda spec: simulation.add_wall(spec, pads={"key": (0, 0, None)}, movable_buttons=True)
        )
        self.model = self.controller.model
        self.button_id = self.model.geom("key").id
        self.hand_id = self.model.geom("robot/right_hand_collision").id
        self.wall_id = self.model.geom("wall").id
        self.button_frame = self.model.body("key_frame").mocapid.item()
        self.button_joint = self.model.joint("key").qposadr.item()
        self.press_steps = round(simulation.PRESS_HOLD / self.model.opt.timestep)
        self.joints = deploy.JointControl.load()
        if self.joints.names != self.controller.layout["joint_names"]:
            raise ValueError("仿真与部署的关节顺序不同")
        np.testing.assert_allclose(self.substeps * self.model.opt.timestep, deploy.PERIOD)
        np.testing.assert_allclose(self.model.actuator_gainprm[self.controller.ctrl, 0], self.joints.kp)
        np.testing.assert_allclose(-self.model.actuator_biasprm[self.controller.ctrl, 2], self.joints.kd)
        # 下蹲期间按仿真关节的物理范围检查实测角度，为求解器的弹性约束留出一度。
        lower, upper = self.model.jnt_range[self.model.actuator_trnid[self.controller.ctrl, 0]].T
        tolerance = np.deg2rad(1.0)
        self.squat_joints = replace(self.joints, lower=lower - tolerance, upper=upper + tolerance)
        configs = deploy.HERE / "configs"
        self.limits = deploy.LiveLimits.load(configs / "live_limits.a480.json")
        self.buttons = Buttons.from_mapping(json.loads((configs / "remote_buttons.preview.json").read_text()))
        self.measured = deploy.StandingPose.load(
            deploy.HERE / "g1_motion_readonly/measured_standing_20261204T065612Z.npz", self.joints.names
        )
        self.standby = deploy.StandingPose.load(STANDING_REFERENCE, self.joints.names)
        self.session = deploy.motion.load_inference(model_path)
        self.sole_sides = {geom: side for side, group in enumerate(self.controller.foot_geoms) for geom in group}

    def reset(self, z=DEFAULT_Z, *, xy=TARGET_XY, measurement_pose=None, button_height=None):
        target = checked_point(*xy, z)
        data = mujoco.MjData(self.model)
        q, quat = self.measured.q, self.measured.quaternion
        if measurement_pose is not None:
            q, base = measurement_pose
            quat = np.empty(4)
            mujoco.mju_mat2Quat(quat, base.ravel())
        data.qpos[3:7] = deploy.align_quats(quat[None], np.eye(3))[0]
        data.qpos[self.controller.qpos] = q
        data.ctrl[self.controller.ctrl] = q
        mujoco.mj_forward(self.model, data)
        bottom = min(data.geom_xpos[i, 2] - self.model.geom_size[i, 0]
                     - abs(data.geom_xmat[i, 8]) * self.model.geom_size[i, 1] for i in self.sole_sides)
        data.qpos[2] -= bottom

        # 从水平骨盆坐标输入时，墙面沿与机器人对齐的水平轴放置。
        offset = target if measurement_pose is not None else deploy.motion.rotation(data.qpos[3:7]) @ target
        if offset[0] <= 0:
            raise ValueError("初始键面应位于机器人的前方")
        if button_height is None:
            button_height = data.qpos[2] + offset[2]
        face = np.array([simulation.FACE_X, target[1], button_height])
        wall = self.model.geom(self.wall_id)
        if abs(face[2] - wall.pos[2]) + simulation.RADIUS > wall.size[2]:
            raise ValueError("键帽超出固定墙面的高度")
        # 补偿仿真初始骨盆的倾斜，让键帽沿墙上的同一条竖线布置。
        data.qpos[:2] = face[:2] - offset[:2]
        data.mocap_pos[self.button_frame, 1:] = face[1:]
        mujoco.mj_forward(self.model, data)
        if any(self.wall_id in contact.geom or self.button_id in contact.geom for contact in data.contact):
            raise ValueError("该高度下，机器人初始姿态与墙面或键帽接触")

        self.target, self.data = target, data
        self.wall = WallButtons(self.joints, target, wall_yaw=0.0)
        max_press_tilt = max(reach.max_tilt for reach in self.wall.reaches.values()) + STANDING_POSE_ERROR_RAD
        self.press_limits = replace(self.limits, max_tilt_rad=max(self.limits.max_tilt_rad, max_press_tilt))
        self.sequence = MotionSequence(self.standby, self.joints, deploy.HIGH_REFERENCE, self.wall)
        self.policy = deploy.MotionPolicy(self.session, self.joints)
        self.commanded = q.copy()
        self.motor_feedforward = np.zeros_like(self.commanded)
        self.button_peak = 0.0
        self.button_pressed = None
        self.button_contact_steps = 0
        self.tick = 0
        self.previous_keys = 0

    def observe_target(self, state):
        # 以轴座为准，观测键帽未压下时的表面中心。
        face = self.data.mocap_pos[self.button_frame] + [simulation.FACE_X, 0, 0]
        return deploy.motion.rotation(state.quaternion).T @ (face - self.data.qpos[:3])

    def control(self, keys):
        event = self.buttons.edge(self.previous_keys, keys)
        self.previous_keys = keys
        if self.sequence.phase == Phase.WAITING and event != "takeover":
            return False
        data, robot = self.data, self.controller
        state = deploy.RobotState(
            data.time, self.tick, 0, data.qpos[3:7].copy(), data.sensor("robot/imu_ang_vel").data.copy(),
            data.qpos[robot.qpos].copy(), data.qvel[robot.qvel].copy(),
            data.qfrc_actuator[robot.qvel] + self.motor_feedforward, keys,
        )
        squatting = (self.sequence.phase == Phase.WALL
                     and self.sequence.reference.reach.max_tilt > self.limits.max_tilt_rad)
        joints = self.squat_joints if squatting else self.joints
        limits = self.press_limits if squatting else self.limits
        deploy.check_robot(state, joints, limits, 0, enable=self.buttons.enable, exit_buttons=self.buttons.exit)
        if self.sequence.phase == Phase.WAITING:
            self.sequence.begin(state)
            event = None
        if event == "stand" and self.wall.initial_target is not None:
            self.wall.initial_target = self.observe_target(state)
        if event == "high" and self.sequence.phase == Phase.STAND:
            self.wall.set_target(*self.observe_target(state))
        previous_phase = self.sequence.phase
        raw = self.sequence.step(state, event, self.policy, self.press_limits)
        if self.sequence.phase == Phase.WALL and previous_phase != Phase.WALL:
            self.button_peak = 0.0
            self.button_pressed = False
            self.button_contact_steps = 0
        self.commanded = deploy.bounded_target(raw, self.commanded, state, self.joints, self.limits,
                                               brake_joints=self.wall.arm)
        position, self.motor_feedforward = self.sequence.motor_targets(self.commanded, self.joints, self.limits)
        self.policy.record_applied(self.commanded)
        data.ctrl[robot.ctrl] = position
        waist = self.sequence.balance.waist
        data.qfrc_applied[robot.qvel[waist]] = self.motor_feedforward[waist]
        self.tick += 1
        return True

    @property
    def button_travel(self):
        return max(0.0, float(self.data.qpos[self.button_joint]))

    def physics_step(self):
        mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        if self.sequence.phase == Phase.WALL:
            travel = self.button_travel
            self.button_peak = max(self.button_peak, travel)
            if not self.button_pressed:
                target_pair = {self.hand_id, self.button_id}
                pressed = travel >= simulation.TRIGGER and any(
                    set(contact.geom) == target_pair for contact in self.data.contact
                )
                self.button_contact_steps = self.button_contact_steps + 1 if pressed else 0
                self.button_pressed = self.button_contact_steps >= self.press_steps


def run_button_trial(target, measurement_pose, button_height, model_path, *, limits_path=None, output=None,
                     on_frame=None):
    """自动完成定点仿真的接管、换姿、按压、回弹和回站。"""
    sim = StandingSimulation(model_path)
    if limits_path is not None:
        sim.limits = deploy.LiveLimits.load(limits_path)
    sim.reset(target[2], xy=target[:2], measurement_pose=measurement_pose, button_height=button_height)
    sequence, buttons = sim.sequence, sim.buttons
    pads = {sim.button_id: 0}
    samples, poses, phases = [], [], []
    requested_stand = requested_press = False
    reference = None
    steady_steps = 0
    planned_reference = PATHS[sim.wall.nearest(button_height)[0]].stem
    for tick in range(round(30 / deploy.PERIOD)):
        action = None
        if tick == 0:
            action = "takeover"
        elif sequence.hold_ready and not requested_stand:
            action = "stand"
            requested_stand = True
        elif sequence.stand_ready and not requested_press:
            action = "high"
            requested_press = True
        sim.control(buttons.enable | buttons.actions.get(action, 0))
        pressing = sequence.phase == Phase.WALL
        if action == "high":
            if not pressing:
                raise ValueError("该目标未通过当前站位的按压检查")
            name = next(name for name, reach in sim.wall.reaches.items() if reach is sequence.reference.reach)
            reference = PATHS[name].stem
        for _ in range(sim.substeps):
            sim.physics_step()
            hand, other, wall_force = simulation.contact_forces(sim.model, sim.data, pads, sim.hand_id, sim.wall_id)
            samples.append((sim.data.qpos[sim.button_joint], hand[0], other[0], wall_force, pressing))
        poses.append(sim.data.qpos.copy())
        phases.append(sequence.phase.value)
        if on_frame is not None:
            on_frame(sim.model, sim.data, sequence.phase.value, sim.button_travel, reference or planned_reference)
        standing = reference is not None and sequence.phase == Phase.STAND and sequence.stand_ready
        steady_steps = steady_steps + 1 if standing else 0
        if steady_steps * deploy.PERIOD >= 3:
            break

    travel, hand, other, wall_force, pressing = np.asarray(samples).T
    dt = sim.model.opt.timestep
    trigger, wrong, released = simulation.score_button(travel[:, None], hand[:, None], other[:, None],
                                                        pressing.astype(bool), 0, dt, ("key",))
    standing_s = steady_steps * deploy.PERIOD
    result = dict(reference=reference, model=str(model_path), measurement_target_m=list(target),
                  height_above_ground_m=button_height, peak_travel_mm=float(travel.max() * 1000),
                  peak_wall_force_n=float(wall_force.max()), trigger_s=trigger, released=released,
                  wrong_contact=bool(wrong), standing_after_press_s=standing_s,
                  success=trigger is not None and released and not wrong and standing_s >= 3)
    if output is not None:
        output.mkdir(parents=True)
        (output / "report.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        np.savez_compressed(output / "trace.npz", fps=1 / deploy.PERIOD, qpos=poses, phase=phases,
                            button_dt_s=dt, button_travel_m=travel, button_hand_force_n=hand,
                            button_other_force_n=other, button_wall_force_n=wall_force,
                            button_active=pressing.astype(bool))
    return result
