"""使用背包场景和实测锁定站姿运行连续闭环。"""

import unittest
from types import SimpleNamespace
from time import monotonic_ns

import mujoco as mj
import numpy as np

from velocity_deployment.observe_robot import HERE, NAMES, Reading
from velocity_deployment.robot_standing import VelocityPackage, limit_estimated_torque
from velocity_deployment.velocity import (
    VelocityModel,
    VelocityControl,
    MODEL_BUTTONS,
    ZERO_BUTTONS,
    WALK_BUTTONS,
)

WEIGHTS = HERE.parent / "checkpoint_test/velocity-step-000250/policy_velocity.onnx"


class ClosedLoop(unittest.TestCase):
    def test_walk_brake_turn(self):
        self.route(True)

    def test_turn_from_stand(self):
        self.route(False)

    def test_direct_brake(self):
        self.route(True, direct=True)

    def route(self, walk, direct=False):
        scene = HERE.parent / "G1_work/artifacts/p7-backpack-iter-002048-aligned/scene/scene.xml"
        robot = mj.MjModel.from_xml_path(str(scene))
        robot.opt.timestep = 0.005
        robot.opt.iterations, robot.opt.ls_iterations = 30, 50
        robot.opt.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
        data = mj.MjData(robot)
        slots = [robot.actuator("robot/" + n).id for n in NAMES]
        joints = [robot.joint("robot/" + n).id for n in NAMES]
        qaddr, vaddr = robot.jnt_qposadr[joints], robot.jnt_dofadr[joints]
        p = VelocityPackage()
        model = VelocityModel(p, WEIGHTS)
        with np.load(HERE / "assets/standing.npz") as asset:
            data.qpos[qaddr] = asset["captured_q"]
            data.qpos[3:7] = asset["captured_quat"]
        data.qpos[2] = 0.85
        mj.mj_forward(robot, data)
        feet = [
            i
            for i in range(robot.ngeom)
            if robot.geom(i).name.startswith(("robot/left_foot", "robot/right_foot"))
        ]
        self.assertTrue(feet)
        robot.geom_friction[feet, 0] = 1.0
        ground = robot.geom("terrain").id
        data.qpos[2] -= min(mj.mj_geomDistance(robot, data, ground, i, 1.0, None) for i in feet)
        mj.mj_forward(robot, data)
        state = np.column_stack((data.qpos[qaddr], data.qvel[vaddr], np.zeros(29), np.ones(29)))
        hold = p.damping_frame(state)
        with np.load(HERE / "assets/standing.npz") as asset:
            hold[:, 2:4] = asset["captured_command"][:, 2:4]
        control = VelocityControl(model, hold)
        torso = robot.body("robot/torso_link").id
        anchor = data.xpos[torso].copy()
        jacobian = np.zeros((3, robot.nv))
        legs = [
            ("hold", 1, 0, 0, 0, "HOLD"),
            ("transfer", 70, MODEL_BUTTONS, 0, 0, "ZERO_READY"),
            ("ready", 1, 0, 0, 0, "ZERO_READY"),
            ("stand", 200, ZERO_BUTTONS, 0, 0, "ZERO_VEL_STAND"),
            ("forward03", 150, WALK_BUTTONS, 0.3, 0, "WALK"),
            ("forward05", 150, 0, 0.5, 0, "WALK"),
            ("decelerate", 100, 0, 0, 0, "WALK"),
            ("brake", 220, ZERO_BUTTONS, 0, 0, "ZERO_VEL_STAND"),
            ("left", 150, WALK_BUTTONS, 0, 0.5, "WALK"),
            ("right", 150, 0, 0, -0.5, "WALK"),
            ("finish", 200, ZERO_BUTTONS, 0, 0, "ZERO_VEL_STAND"),
        ]
        if not walk:
            legs = [leg for leg in legs if leg[0] not in ("forward03", "forward05", "decelerate", "brake")]
        if direct:
            legs = [leg for leg in legs if leg[0] != "decelerate"]
        for label, steps, key, vx, wz, expected in legs:
            speeds = []
            for i in range(steps):
                state[:, 0], state[:, 1] = data.qpos[qaddr], data.qvel[vaddr]
                msg = SimpleNamespace(
                    decoded_state_values=state,
                    motor_state=[],
                    mode_machine=5,
                    mode_pr=0,
                    imu_state=SimpleNamespace(quaternion=data.qpos[3:7], gyroscope=data.qvel[3:6]),
                )
                _, base, gyro = p.validate_state(Reading(monotonic_ns(), 1, msg))
                vx_max = p.config["velocity_bounds"][0][1]
                wz_max = p.config["velocity_bounds"][2][1]
                stick = (0, 0.08 + 0.92 * vx / vx_max if vx else 0, -wz / wz_max, 0)
                frame = control.step(state, base, gyro, stick, key if i == 0 else 0, round(data.time * 1e9))
                virtual = control.phase in ("ZERO_READY", "ZERO_VEL_STAND", "WALK")
                control.submitted(frame)
                support = (
                    1.0
                    if label in ("hold", "transfer", "ready")
                    else max(0.0, 1.0 - i / 50)
                    if label == "stand"
                    else 0.0
                )
                for _ in range(4):
                    state[:, 0], state[:, 1] = data.qpos[qaddr], data.qvel[vaddr]
                    state[:, 2] = data.actuator_force[slots]
                    p.validate_state(Reading(monotonic_ns(), 1, msg))
                    applied = frame.copy()
                    if virtual:
                        p.protect_position(applied, state)
                    limit_estimated_torque(applied, state, p.torque_limits, p.config["torque_fraction"])
                    p.validate_frame(applied, state)
                    robot.actuator_gainprm[slots, 0] = applied[:, 2]
                    robot.actuator_biasprm[slots, 0] = applied[:, 4]
                    robot.actuator_biasprm[slots, 1:3] = -applied[:, 2:4]
                    data.ctrl[slots] = applied[:, 0]
                    mj.mj_forward(robot, data)
                    mj.mj_jacBody(robot, data, jacobian, None, torso)
                    force = 800 * (anchor - data.xpos[torso]) - 60 * jacobian @ data.qvel
                    force[2] = max(
                        0.0, force[2] + 0.45 * robot.body_subtreemass[robot.body("robot/pelvis").id] * 9.81
                    )
                    data.qfrc_applied[:] = support * (jacobian.T @ force)
                    mj.mj_step(robot, data)
                self.assertGreater(data.qpos[2], 0.48)
                speeds.append(
                    [
                        data.qvel[:2] @ base[:2, 0] / np.linalg.norm(base[:2, 0]),
                        base[2] @ data.qvel[3:6],
                        np.linalg.norm(data.qvel[:2]),
                    ]
                )
            mean = np.mean(speeds[-50:], axis=0)
            print(label, control.phase, "末秒平均前速、偏航速度、水平速率", mean, flush=True)
            self.assertEqual(control.phase, expected)
            if vx:
                self.assertLess(abs(mean[0] - vx), 0.18)
            if wz:
                self.assertLess(abs(mean[1] - wz), 0.25)
            if label in ("brake", "finish"):
                self.assertLess(mean[2], 0.05)
