"""用真机独立站姿验证完整动作，并对照第 108 至 111 帧的左膝反馈。"""

import json
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np

from align_sim import OUTPUT, ROOT, SOURCE, ReferenceEvaluator, a483, scene
from standing_handover_fixed.robot_standing import StandingPlan, predicted_torque, rotation


OUT = OUTPUT.parent / "knee-replay"
WINDOW_FIRST_FRAME = 108


def initialize(controller, feet, state, quaternion, gyro, *, right_foot_support):
    model = controller.model
    data = scene.initialize(model, controller, set.union(*controller.foot_geoms), dict(
        pelvis_quaternion_wxyz=quaternion, joint_position_rad=state[:, 0], joint_velocity_rad_s=state[:, 1],
    ))
    data.qvel[3:6] = gyro
    stance = feet[1:] if right_foot_support else feet
    jac = np.empty((3, model.nv))
    for site in stance:
        mujoco.mj_jacSite(model, data, jac, None, site)
        data.qvel[:3] -= jac[:, 3:] @ data.qvel[3:] / len(stance)
    if right_foot_support:
        # 把最低脚底移至接触面，避免截取动态中途状态时引入初始穿透。
        data.qpos[2] += .001
    mujoco.mj_forward(model, data)
    return data


class Replay:
    def __init__(self, package, controller, data, mode):
        self.package = package
        self.controller = controller
        self.data = data
        self.mode = mode
        self.substeps = round(package.dt / controller.model.opt.timestep)
        self.peak_speed = 0.
        self.peak_left_knee_speed = 0.
        self.stop = None

    def feedback(self):
        return scene.joint_feedback(self.controller, self.data, self.mode)

    def check(self, state, frame, substep):
        controller, data = self.controller, self.data
        knee_speed = state[self.package.motor.left_knee, 1]
        self.peak_left_knee_speed = max(self.peak_left_knee_speed, abs(knee_speed))
        self.peak_speed = max(self.peak_speed, np.abs(state[:, 1]).max())
        problem = self.package.motor.check_feedback(state[:, 0], state[:, 1], state[:, 2], data.xmat[controller.anchor, 8])
        if problem is not None:
            fastest = int(np.abs(state[:, 1]).argmax())
            self.stop = dict(frame=frame, offset_ms=substep * controller.model.opt.timestep * 1000,
                             reason=problem, fastest_joint=a483.NAMES[fastest], left_knee_speed_rad_s=knee_speed)
        return self.stop is None

    def drive(self, command, frame):
        controller, data = self.controller, self.data
        for substep in range(self.substeps):
            state = self.feedback()
            if not self.check(state, frame, substep):
                return False
            self.package.validate_frame(command, state)
            data.ctrl[controller.ctrl] = predicted_torque(command, state)
            mujoco.mj_step(controller.model, data)
        mujoco.mj_forward(controller.model, data)
        return self.check(self.feedback(), frame, self.substeps)

    def summarize(self):
        return dict(stop=self.stop, peak_joint_speed_rad_s=self.peak_speed,
                    peak_left_knee_speed_rad_s=self.peak_left_knee_speed)


def recorded_window(package, controller, feet, capture, *, revised):
    actions = capture["action_command"]
    first = WINDOW_FIRST_FRAME - 1
    previous = actions[first - 1].copy()
    data = initialize(controller, feet, capture["action_state"][first], capture["action_quaternion"][first],
                      capture["action_gyro"][first], right_foot_support=True)
    replay = Replay(package, controller, data, previous[:, 5])
    motor = package.motor
    knee = motor.left_knee
    samples = []
    for index in range(first, len(actions)):
        command = actions[index].copy()
        before = replay.feedback()
        if revised:
            # 保留实机记录的其余关节指令，仅用现行控制计算重做左膝指令。
            motor.previous = previous[:, 0].copy()
            raw = command[:, 0] + command[:, 4] / command[:, 2]
            target, feedforward = motor.update(raw, before[:, 0], before[:, 1], gains=command[:, 2:4].T,
                                               limit_left_knee=True)
            command[knee, [0, 4]] = [target[knee], feedforward[knee]]
        previous = command
        completed = replay.drive(command, index + 1)
        samples.append(dict(frame=index + 1, knee_position_target_rad=command[knee, 0],
                            knee_feedforward_nm=command[knee, 4], knee_speed_at_start_rad_s=before[knee, 1],
                            knee_speed_at_finish_rad_s=replay.feedback()[knee, 1]))
        if not completed:
            break
    return dict(replay.summarize(), frames=samples)


def independent_playback(package, controller, feet, capture):
    initial_command = capture["last_stand_command"]
    state = capture["action_state"][0]
    measured_base = rotation(capture["heading_quaternion"])
    trial = a483.A483Trial(package, a483.A483Reference(SOURCE, package))
    plan = StandingPlan(package, initial_command, state, measured_base, reference=trial.reference_for(measured_base))
    trial.begin(plan, SimpleNamespace(remote=lambda: (0, 0, False)), 0)
    trial.handover_ns = -2_000_000_000
    trial.phase = a483.READY
    period_ns = round(package.dt * 1e9)
    stand_count = len(capture["stand_state"])
    for index, (feedback, quat, gyro) in enumerate(zip(capture["stand_state"], capture["stand_quaternion"],
                                                       capture["stand_gyro"], strict=True)):
        trial.command(feedback, rotation(quat), gyro, (index - stand_count) * period_ns, infer=package.infer)
    package.motor.previous = initial_command[:, 0].copy()
    plan.reference = trial.clip
    trial.phase = a483.PLAY

    data = initialize(controller, feet, state, capture["action_quaternion"][0], capture["action_gyro"][0],
                      right_foot_support=False)
    replay = Replay(package, controller, data, initial_command[:, 5])
    poses, phases = [], []
    for step in range(len(trial.clip.joints) + round(10 / package.dt)):
        feedback = replay.feedback()
        base = rotation(data.qpos[3:7])
        gyro = data.sensor(controller.gyro).data.copy()
        now_ns = step * period_ns
        if step:
            trial.update(feedback, base, gyro, now_ns, foot_separation=data.site_xpos[feet[0]] - data.site_xpos[feet[1]])
        poses.append(data.qpos.copy())
        phases.append(trial.phase)
        if trial.result is not None:
            break
        command = trial.command(feedback, base, gyro, now_ns, infer=package.infer)
        trial.target_written(trial.phase, trial.step, now_ns)
        if not replay.drive(command, trial.step + 1):
            break
    np.testing.assert_array_equal(data.xfrc_applied, 0.)
    return dict(replay.summarize(), sent_frames=len(trial.sent_times), result=trial.result), poses, phases


def main():
    with np.load(OUT / "hardware-195109.npz", allow_pickle=False) as archived:
        capture = dict(archived)
    np.testing.assert_array_equal(capture["joint_names"], a483.NAMES)
    package = a483.A483Package(a483.HERE / "assets/standing.npz", ROOT / "checkpoint_test/configs/live_limits.a483.json")
    package.session = ReferenceEvaluator(str(a483.HERE / "assets/policy_motion.onnx"))
    _, controller, feet, _, _ = scene.build_scene()
    model = controller.model
    model.opt.noslip_iterations = 10
    model.geom_friction[sorted(set.union(*controller.foot_geoms) | controller.ground_geoms), 0] = .6

    with patch.object(package.motor, "measured_speed_limit", 3.0):
        original = recorded_window(package, controller, feet, capture, revised=False)
    revised = recorded_window(package, controller, feet, capture, revised=True)
    full, poses, phases = independent_playback(package, controller, feet, capture)
    knee = package.motor.left_knee
    commands = capture["action_command"][:, knee]
    targets = commands[:, 0] + commands[:, 4] / commands[:, 2]
    report = dict(run=capture["run"].item(), hardware_stop_knee_speed_rad_s=capture["stop_state"][knee, 1],
                  historical_speed_limit_rad_s=3.0, trial_speed_limit_rad_s=package.motor.measured_speed_limit,
                  hardware_effective_knee_target_rate_109_to_110_rad_s=(targets[109]-targets[108]) / package.dt,
                  left_knee_extension_target_limit_rad_s=package.motor.left_knee_step_limit / package.dt,
                  recorded_window_original=original, recorded_window_revised=revised, full_from_independent_pose=full)
    (OUT / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    np.savez_compressed(OUT / "trace.npz", fps=1 / package.dt, qpos=poses, phase=phases)
    print(json.dumps(report, ensure_ascii=False), flush=True)
    if (original["stop"] is None or original["stop"]["frame"] != 111
            or original["stop"]["fastest_joint"] != a483.NAMES[knee]):
        raise RuntimeError("原指令未重现第 111 帧左膝超速")
    if revised["stop"] is not None or revised["frames"][-1]["frame"] != 111:
        raise RuntimeError("修订指令未通过第 111 帧复现工况")
    if full["sent_frames"] != 216 or full["result"] is None or full["stop"] is not None:
        raise RuntimeError("从实测独立站姿开始的完整仿真未通过")


if __name__ == "__main__":
    main()
