"""在软 PD 和 SuperMimic 下验证先对准再开放前推参考。"""
import argparse
import csv
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

OUT = Path(__file__).resolve().parent
BASE = OUT.parent
sys.path.insert(0, str(BASE))
from simulate import (ARM, BUNDLE, LIMITS, MODEL, TIP_NAME, CAP, SUPPORT, a483, fixture,
                      longest_run, load_calibrated_clip, scene, StandingModel, StandingReference,
                      wall_buttons, yaw_matrix)
from replan_reference import ReferenceArm, make_waypoints
from standing_handover_fixed.control import smoothstep

Y_Z_TOLERANCE_M = .010
STEADY_TICKS = 5
ALIGN_TIMEOUT_S = 8.
CORRECTION_RATE_M_S = .045
BIAS_LIMIT_M = .075
READY_FORWARD_RANGE_M = (-.260, -.080)
SETTLE_S = 3.


class StageReference:
    """冻结一段未来参考，按输入端的关节角修正对准姿态。"""

    def __init__(self, clip, align_frame, n, ramp_seconds):
        self.clip = clip
        self.align_frame = align_frame
        self.n = n
        self.frame = 0
        self.open = False
        self.ramp_seconds = ramp_seconds
        self.progress_rate = 0.
        self.aligned_slerp = None
        self.yz_maps = None
        self.yz_delta = np.zeros(2)
        self.arm_goal = clip.joints[align_frame, ARM].copy()

    def goal(self, _count, base):
        if self.open:
            if self.ramp_seconds == 0. and self.yz_maps is None:
                self.clip.frame = int(self.frame)
                return self.clip.goal(_count, base)
            last = len(self.clip.joints) - 1
            indices = np.minimum(self.frame + self.progress_rate * self.clip.offsets, last)
            left = indices.astype(int)
            fraction = (indices - left)[:, None]
            right = np.minimum(left + 1, last)
            joints = self.clip.joints[left] + fraction * (self.clip.joints[right] - self.clip.joints[left])
            if self.yz_maps is not None:
                left_arm, right_arm = self.clip.joints[left][:, ARM], self.clip.joints[right][:, ARM]
                left_delta = np.clip(left_arm + self.yz_maps[left] @ self.yz_delta,
                                     *self.arm_limits.T) - left_arm
                right_delta = np.clip(right_arm + self.yz_maps[right] @ self.yz_delta,
                                      *self.arm_limits.T) - right_arm
                joints[:, ARM] += left_delta + fraction * (right_delta - left_delta)
                joints[:, self.n + ARM] += (right_delta - left_delta) / self.dt
            joints[:, self.n:] *= self.progress_rate
            relative = (base.T @ self.aligned_slerp(indices).as_matrix())[..., :2]
            return np.concatenate((joints.ravel(), relative.ravel())).astype(np.float32)
        indices = np.minimum(self.frame + self.clip.offsets, self.align_frame)
        joints = self.clip.joints[indices].copy()
        hold = indices == self.align_frame
        joints[np.ix_(hold, ARM)] = self.arm_goal
        joints[hold, self.n:] = 0.
        relative = (base.T @ self.clip.aligned[indices])[..., :2]
        return np.concatenate((joints.ravel(), relative.ravel())).astype(np.float32)


def fit_alignment(kin, frame, target, nominal, previous, limits):
    kin.data.qpos[:] = kin.poses[frame]
    kin.data.qpos[kin.arm_qpos] = previous
    low = np.maximum(limits[:, 0], previous - .025)
    high = np.minimum(limits[:, 1], previous + .025)
    regularization = .004

    def residual(angles):
        return np.r_[kin.hand_at(angles) - target, regularization * (angles - nominal)]

    def jacobian(angles):
        point = kin.hand_at(angles)
        mujoco.mj_comPos(kin.model, kin.data)
        mujoco.mj_jac(kin.model, kin.data, kin.jacobian, None, point, kin.body)
        return np.vstack((kin.jacobian[:, kin.dofs], regularization * np.eye(len(ARM))))

    fit = least_squares(residual, np.clip(previous, low, high), jac=jacobian, bounds=(low, high),
                        max_nfev=12, ftol=2e-6, xtol=2e-6, gtol=1e-8)
    if not np.all(np.isfinite(fit.x)):
        raise ValueError("对准参考逆运动学返回非有限值")
    return fit.x


def alignment_maps(kin, arm, start, last_press, withdraw):
    """把键面内的参考修正换算为右臂参考角增量。"""
    maps = np.zeros((len(arm), len(ARM), 2))
    sideways_and_height = np.eye(3)[:, 1:]
    damping = .015**2 * np.eye(3)
    for frame in range(start, withdraw):
        kin.data.qpos[:] = kin.poses[frame]
        point = kin.hand_at(arm[frame])
        mujoco.mj_comPos(kin.model, kin.data)
        mujoco.mj_jac(kin.model, kin.data, kin.jacobian, None, point, kin.body)
        jac = kin.jacobian[:, kin.dofs]
        fade = 1. - smoothstep((frame - last_press) / (withdraw - last_press))
        maps[frame] = fade * jac.T @ np.linalg.solve(jac @ jac.T + damping, sideways_and_height)
    return maps


def release_progress(elapsed, duration):
    """返回推进速度与从放行以来走过的参考时间。"""
    if duration <= 0.:
        return 1., elapsed
    if elapsed >= duration:
        return 1., elapsed - .5 * duration
    unit = elapsed / duration
    # 五次平滑曲线的积分，保证参考时间与推进速度一致。
    advance = duration * unit**4 * (2.5 - 3. * unit + unit**2)
    return float(smoothstep(unit)), advance


def run(output=OUT, ramp_seconds=0., correct_during_push=False):
    if not np.isfinite(ramp_seconds) or ramp_seconds < 0.:
        raise ValueError("放行时间应为有限非负数")
    output.mkdir(parents=True, exist_ok=True)
    package = a483.A483Package(BUNDLE, LIMITS)
    entry, original, _ = load_calibrated_clip(package, "mid_button_push_002__A484")
    with np.load(BASE / "右臂参考.npz", allow_pickle=False) as file:
        np.testing.assert_array_equal(file["joint_names"], a483.NAMES)
        marker = file["target_xyz"].copy()
        planned_arm = file["joint_position_rad"][:, ARM].copy()
        saved_goals = file["planned_tip_xyz"].copy()
        file_yaw = np.radians(file["anchor_yaw_deg"].item())
    n = len(a483.NAMES)
    joints = original.original_joints.copy()
    dt = package.dt
    joints[:, ARM] = planned_arm
    joints[:, n + ARM] = np.gradient(planned_arm, dt, axis=0)
    joints[np.ix_([0, len(joints) - 1], n + ARM)] = 0.
    remaining = np.setdiff1d(np.arange(n), ARM)
    untouched = np.r_[remaining, n + remaining]
    np.testing.assert_array_equal(joints[:, untouched], original.joints[:, untouched])
    clip = a483.ActionReference.from_arrays(package, joints, original.orientations)
    clip.aligned = clip.heading_for(np.eye(3)) @ clip.orientations
    kin = ReferenceArm(original.joints[:, :n], clip.aligned, BASE / "fingertip_kinematics.xml")
    goals, weights, span = make_waypoints(marker, kin.positions(original.joints[:, ARM]), entry)
    np.testing.assert_allclose(goals, saved_goals, atol=1e-9)
    _, _, align_frame, first_press, last_press, withdraw, finish = span
    staged = StageReference(clip, align_frame, n, ramp_seconds)

    _, controller, feet, _, _ = scene.build_scene(fixture)
    model = controller.model
    with np.load(BASE / "锚定姿态.npz", allow_pickle=False) as initial:
        data = scene.initialize(model, controller, set.union(*controller.foot_geoms), dict(
            joint_position_rad=initial["state"][:, 0],
            joint_velocity_rad_s=initial["state"][:, 1],
            pelvis_quaternion_wxyz=(Rotation.from_euler("z", -file_yaw)
                * Rotation.from_quat(initial["quaternion_wxyz"], scalar_first=True)).as_quat(scalar_first=True),
        ))
    data.qpos[:2] -= data.site_xpos[feet, :2].mean(axis=0)
    mujoco.mj_forward(model, data)
    control = StandingModel(package.layout)
    package.load_model(MODEL)
    stand = StandingReference(clip.joints[0, :n], clip.aligned[0])
    terminal = StandingReference(clip.joints[-1, :n], clip.aligned[-1])
    kp, kd = package.kp.copy(), package.kd.copy()
    limits = package.soft_limits[ARM]
    bounds = model.actuator_forcerange[controller.ctrl]
    substeps = round(dt / model.opt.timestep)
    np.testing.assert_allclose(dt, substeps * model.opt.timestep)
    tip = model.site(TIP_NAME).id
    cap = model.geom(CAP).id
    pole = model.geom("button_pole").id
    slider = model.joint(CAP).qposadr.item()
    mocap = model.body(SUPPORT).mocapid.item()
    wrench = np.empty(6)
    start_origin = np.zeros(3)
    heading = np.eye(3)

    bias = np.zeros(2)
    filtered = None
    stable = 0
    wait_ticks = 0
    release_tick = None
    release_probe = None
    release_bias = None
    reference_index = 0
    inputs = []
    stage = "抬手"
    status = None
    stand_ticks = round(SETTLE_S / dt)
    timeout_ticks = round(ALIGN_TIMEOUT_S / dt)
    finish_tick = None

    extra_ticks = int(np.ceil(ramp_seconds / dt))
    for tick in range(-stand_ticks, len(joints) + timeout_ticks + stand_ticks + extra_ticks):
        if tick == 0:
            start_origin[:2] = data.site_xpos[feet, :2].mean(axis=0)
            heading = yaw_matrix(a483.rotation(data.qpos[3:7]))
            data.mocap_pos[mocap] = start_origin + heading @ marker
            data.mocap_quat[mocap] = Rotation.from_matrix(heading).as_quat(scalar_first=True)
            clip.aligned = heading @ clip.aligned
            terminal = StandingReference(clip.joints[-1, :n], clip.aligned[-1])
            mujoco.mj_forward(model, data)

        error_before = heading.T @ (data.site_xpos[tip] - start_origin) - marker
        closed_goal = None
        if tick < 0:
            label = "站稳"
            goal = stand
            shown_index = -1
        else:
            if stage == "抬手" and reference_index == align_frame:
                stage = "对准"
            if stage == "对准":
                filtered = error_before[1:].copy() if filtered is None else .83 * filtered + .17 * error_before[1:]
                within = np.linalg.norm(error_before[1:]) <= Y_Z_TOLERANCE_M
                in_front = READY_FORWARD_RANGE_M[0] <= error_before[0] <= READY_FORWARD_RANGE_M[1]
                stable = stable + 1 if within and in_front else 0
                if stable >= STEADY_TICKS:
                    release_tick = tick
                    closed_goal = staged.goal(control.goal_frames, a483.rotation(data.qpos[3:7]))
                    planned = goals.copy()
                    fade = 1. - smoothstep((np.arange(len(joints)) - last_press) / (withdraw - last_press))
                    planned[align_frame:, 1:] += fade[align_frame:, None] * bias
                    adjusted = planned_arm.copy()
                    adjusted[align_frame] = staged.arm_goal
                    adapted = kin.solve(planned_arm, adjusted, planned, weights,
                                        np.broadcast_to(limits, (len(joints), len(ARM), 2)),
                                        package.motor.step_limit,
                                        (align_frame, align_frame, align_frame, first_press,
                                         last_press, withdraw, finish), lift_step=.04)
                    np.testing.assert_array_equal(adapted[align_frame], staged.arm_goal)
                    clip.joints[align_frame:, ARM] = adapted[align_frame:]
                    clip.joints[:, n + ARM] = np.gradient(clip.joints[:, ARM], dt, axis=0)
                    clip.joints[np.ix_([0, len(joints) - 1], n + ARM)] = 0.
                    np.testing.assert_array_equal(clip.joints[:, untouched], original.joints[:, untouched])
                    staged.open = True
                    if correct_during_push:
                        release_bias = bias.copy()
                        staged.yz_maps = alignment_maps(kin, clip.joints[:, ARM], align_frame,
                                                        last_press, withdraw)
                        staged.arm_limits = limits
                        staged.dt = dt
                    if ramp_seconds > 0. or correct_during_push:
                        staged.aligned_slerp = Slerp(np.arange(len(joints)), Rotation.from_matrix(clip.aligned))
                    stage = "前推"
                elif wait_ticks >= timeout_ticks:
                    status = "对准超时"
                    break
                else:
                    if not within:
                        step = np.clip(-.9 * filtered * dt, -CORRECTION_RATE_M_S * dt,
                                       CORRECTION_RATE_M_S * dt)
                        bias = np.clip(bias + step, -BIAS_LIMIT_M, BIAS_LIMIT_M)
                    target = goals[align_frame] + np.r_[0., bias]
                    staged.arm_goal = fit_alignment(kin, align_frame, target, planned_arm[align_frame],
                                                    staged.arm_goal, limits)
                    wait_ticks += 1

            if release_tick is not None:
                elapsed_ticks = tick - release_tick
                staged.progress_rate, advance = release_progress(elapsed_ticks * dt, ramp_seconds)
                reference_index = align_frame + (advance / dt if ramp_seconds else elapsed_ticks)
            if stage == "前推" and reference_index >= last_press + 1:
                stage = "撤回"
            if correct_during_push and stage == "前推" and tick > release_tick:
                filtered = .83 * filtered + .17 * error_before[1:]
                if np.linalg.norm(error_before[1:]) > Y_Z_TOLERANCE_M:
                    step = np.clip(-.9 * filtered * dt, -CORRECTION_RATE_M_S * dt,
                                   CORRECTION_RATE_M_S * dt)
                    bias = np.clip(bias + step, -BIAS_LIMIT_M, BIAS_LIMIT_M)
                staged.yz_delta = bias - release_bias
            if reference_index < len(joints):
                staged.frame = reference_index
                goal = staged
                shown_index = int(reference_index + 1e-9)
            else:
                stage = "末帧站立"
                goal = terminal
                shown_index = len(joints)
                if finish_tick is None:
                    finish_tick = tick
            if finish_tick is not None and tick - finish_tick >= stand_ticks:
                status = "完成"
                break
            label = stage

        q = data.qpos[controller.qpos].copy()
        dq = data.qvel[controller.qvel].copy()
        r = a483.rotation(data.qpos[3:7])
        control.observe(q, dq, r, data.sensor(controller.gyro).data.copy())
        target = control.target(goal, r, package.infer)
        np.testing.assert_allclose(target, control.offset + control.scale * control.previous_action)
        if closed_goal is not None:
            action_closed = package.infer(np.stack(control.history)[None], closed_goal[None])
            target_closed = control.offset + control.scale * action_closed
            release_probe = np.degrees(target[ARM] - target_closed[ARM]).tolist()
        cap_force = finger_force = hand_force = pole_force = travel_peak = force_at_end = 0.
        for _ in range(substeps):
            data.ctrl[controller.ctrl] = np.clip(
                kp * (target - data.qpos[controller.qpos]) - kd * data.qvel[controller.qvel], *bounds.T)
            mujoco.mj_step(model, data)
            this_cap = this_finger = this_hand = this_pole = 0.
            for i, contact in enumerate(data.contact):
                if cap not in contact.geom and pole not in contact.geom:
                    continue
                mujoco.mj_contactForce(model, data, i, wrench)
                if cap in contact.geom:
                    this_cap += wrench[0]
                    other = next(g for g in contact.geom if g != cap)
                    name = model.geom(int(other)).name
                    if name == "fingertip_contact":
                        this_finger += wrench[0]
                    elif name == "robot/right_hand_collision":
                        this_hand += wrench[0]
                if pole in contact.geom:
                    this_pole += wrench[0]
            cap_force = max(cap_force, this_cap)
            finger_force = max(finger_force, this_finger)
            hand_force = max(hand_force, this_hand)
            force_at_end = this_cap
            pole_force = max(pole_force, this_pole)
            travel_peak = max(travel_peak, data.qpos[slider])
        mujoco.mj_forward(model, data)
        actual = heading.T @ (data.site_xpos[tip] - start_origin) - marker
        inputs.append(dict(tick=tick, reference_frame=shown_index + 1, stage=label,
                           reference_cursor=float(reference_index + 1),
                           progress_rate=staged.progress_rate,
                           position_error_m=actual, yz_bias_m=bias.copy(), cap_peak_n=cap_force,
                           fingertip_peak_n=finger_force, hand_peak_n=hand_force, pole_peak_n=pole_force,
                           cap_force_end_n=force_at_end, travel_m=float(data.qpos[slider]),
                           travel_peak_m=travel_peak, target=target.copy(),
                           qpos=data.qpos.copy(), before_error_m=error_before.copy()))
        if tick >= 0 and stage == "抬手":
            reference_index += 1

    trace = {key: np.array([row[key] for row in inputs]) for key in inputs[0]}
    error = trace["position_error_m"] * 1000
    yz = np.linalg.norm(error[:, 1:], axis=1)
    valid = trace["tick"] >= 0
    aligning = trace["stage"] == "对准"
    pushing = trace["stage"] == "前推"
    hold = pushing & (trace["reference_frame"] >= first_press + 1)
    before_release = valid if release_tick is None else valid & (trace["tick"] < release_tick)
    summary = dict(
        status=status, frames=len(joints), dt_s=dt, anchor_marker_m=marker.tolist(),
        reference_release_ramp_s=ramp_seconds, correct_during_push=correct_during_push,
        align_frame=align_frame+1, alignment_wait_s=wait_ticks*dt,
        alignment_tolerance_mm=Y_Z_TOLERANCE_M*1000, stable_ticks_required=STEADY_TICKS,
        stable_ticks_at_exit=stable, entered_push=release_tick is not None,
        forward_start_s=None if release_tick is None else release_tick*dt,
        align_best_yz_mm=float(yz[aligning].min()) if aligning.any() else None,
        align_last_xyz_mm=error[aligning][-1].tolist() if aligning.any() else None,
        align_last_yz_mm=float(yz[aligning][-1]) if aligning.any() else None,
        align_end_bias_yz_mm=(trace["yz_bias_m"][aligning][-1]*1000).tolist() if aligning.any() else None,
        push_end_bias_yz_mm=(trace["yz_bias_m"][pushing][-1]*1000).tolist() if pushing.any() else None,
        prepush_cap_peak_n=float(trace["cap_peak_n"][before_release].max()),
        whole_cap_peak_n=float(trace["cap_peak_n"][valid].max()),
        push_cap_peak_n=float(trace["cap_peak_n"][pushing].max()) if pushing.any() else None,
        fingertip_peak_n=float(trace["fingertip_peak_n"][valid].max()),
        hand_peak_n=float(trace["hand_peak_n"][valid].max()),
        whole_pole_peak_n=float(trace["pole_peak_n"][valid].max()),
        max_button_travel_mm=float(trace["travel_peak_m"][valid].max()*1000),
        hold_median_yz_mm=float(np.median(yz[hold])) if hold.any() else None,
        hold_median_xyz_mm=np.median(error[hold], axis=0).tolist() if hold.any() else None,
        push_min_yz_mm=float(yz[pushing].min()) if pushing.any() else None,
        virtual_button_triggered=longest_run(valid & (trace["travel_m"] >= wall_buttons.TRIGGER))*dt
        >= wall_buttons.PRESS_HOLD,
        arm_pd=np.c_[kp[ARM], kd[ARM]].tolist(),
        physics_warnings=np.asarray(data.warning.number).tolist(),
    )
    if release_tick is None:
        assert not np.any(trace["reference_frame"] > align_frame+1)
    else:
        gated = trace["before_error_m"][trace["tick"] == release_tick][0]
        assert np.linalg.norm(gated[1:]) <= Y_Z_TOLERANCE_M
        assert READY_FORWARD_RANGE_M[0] <= gated[0] <= READY_FORWARD_RANGE_M[1]
        summary["release_xyz_error_mm"] = (gated*1000).tolist()
        summary["same_observation_release_target_difference_deg"] = dict(
            zip(np.asarray(a483.NAMES)[ARM].tolist(), release_probe, strict=True))
    np.savez_compressed(output / "执行记录.npz", **trace, marker=marker)
    with (output / "指尖与接触力逐帧.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("时间秒","阶段","参考帧","插值参考帧","推进速度比例","X误差毫米","Y误差毫米","Z误差毫米",
                         "键面内误差毫米","Y参考修正毫米","Z参考修正毫米",
                         "键帽接触力峰值牛","中指接触力峰值牛","右手接触力峰值牛","键帽行程毫米"))
        for i in np.flatnonzero(valid):
            writer.writerow((round(trace["tick"][i]*dt,3),trace["stage"][i],trace["reference_frame"][i],
                             round(trace["reference_cursor"][i],5),round(trace["progress_rate"][i],5),
                             *error[i].round(4),round(yz[i],4),*(1000*trace["yz_bias_m"][i]).round(4),
                             trace["cap_peak_n"][i],trace["fingertip_peak_n"][i],trace["hand_peak_n"][i],
                             1000*trace["travel_peak_m"][i]))
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ramp-s", type=float, default=0.)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--correct-during-push", action="store_true")
    args = parser.parse_args()
    run(args.output, args.ramp_s, args.correct_during_push)
