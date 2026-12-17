from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import argparse
import json

import mujoco
import numpy as np

from contact_reference import ContactReference
from g1_kinematics import Geometry
from motion_deploy import JointControl
from standing_handover_fixed import robot_standing as robot
from standing_handover_fixed.aligned_stand import LEFT_ANKLE
from standing_handover_fixed.control import smoothstep
from standing_handover_fixed.remote_control import BUTTON_NAMES, MODEL_BUTTONS, RemoteStart
from verify_balance import BUNDLE, NAMES, Trial, scene

parser = argparse.ArgumentParser()
parser.add_argument("--case", default="main")
parser.add_argument("--first-swing", choices=("left", "right"), default="left")
parser.add_argument("--step-height", type=float, default=.035)
parser.add_argument("--swing-time", type=float, default=.96)
parser.add_argument("--transfer-time", type=float, default=.88)
parser.add_argument("--body-drop", type=float, default=.06)
parser.add_argument("--transfer-fraction", type=float, default=.84)
parser.add_argument("--settle-second-step", action="store_true")
parser.add_argument("--right-swing-height", type=float, default=.055)
args = parser.parse_args()
if args.settle_second_step and args.first_swing != "left":
    parser.error("本轮先让左脚落地承重，再抬右脚")
out = Path(__file__).resolve().parent / args.case
out.mkdir(exist_ok=True)
root = Path.cwd()
initial_trace = Path("/tmp/g1-next-a076-standing.5LdVGs/active_hold.npz")
source = root / "G1_work/runs/bones-seed-paper-129514-20261127/references/231018/high_button_push_001__A483.npz"
with np.load(source, allow_pickle=False) as clip:
    np.testing.assert_array_equal(clip["joint_names"], NAMES)
    frame_count = len(clip["joint_pos"])
    fps = float(clip["fps"])
with patch.object(scene, "BUNDLE", BUNDLE), patch.object(
    scene, "StandingPackage", lambda name: robot.StandingPackage(name, max_tilt_deg=15.0)
):
    package, controller, feet, _, _ = scene.build_scene()
model = controller.model
model.opt.noslip_iterations = 10
np.testing.assert_allclose(
    [model.geom_friction[geom, 0] for group in controller.foot_geoms for geom in group], 0.6,
)
joints = JointControl.load()
np.testing.assert_array_equal(joints.names, NAMES)
dt = model.opt.timestep
period = package.dt
np.testing.assert_allclose(fps * period, 1)
period_ns = round(period * 1e9)
R1X = (1 << BUTTON_NAMES.index("R1")) | (1 << BUTTON_NAMES.index("X"))
A076 = "主动平衡保持 A076"
TAKE = "R1+A 在 A076 全身接手"
SUPPORTED = "76000 全量待机，轻承托"
UNLOAD = "A076 卸力"
FREE = "A076 零承托待机"
BRIDGE = "R1+X 起步并换步到 A483"
PLAY = "逐帧播放 A483"
RETURN = "换步回 A076"
HOLD = "A076 回站保持"

class GuardedTrial(Trial):
    def step(self):
        super().step()
        ankle = self.data.qpos[self.c.qpos[LEFT_ANKLE]]
        low, high = package.soft_limits[LEFT_ANKLE]
        if not low <= ankle <= high:
            raise RuntimeError("左踝俯仰角超出软限位")

with np.load(initial_trace, allow_pickle=False) as trace:
    last_two = trace["qpos"][-2:].copy()
initial_velocity = np.empty(model.nv)
mujoco.mj_differentiatePos(model, initial_velocity, dt, last_two[0], last_two[1])
fixture = dict(joint_position_rad=last_two[-1, controller.qpos],
               joint_velocity_rad_s=initial_velocity[controller.qvel],
               pelvis_quaternion_wxyz=last_two[-1, 3:7])
trial = GuardedTrial(args.case, package, controller, feet, joints, Geometry(joints), fixture, initial_velocity[3:6])
trial.data.qpos[:] = last_two[-1]
trial.data.qvel[:] = initial_velocity
mujoco.mj_forward(model, trial.data)
trial.hook = trial.suspension_point() + [0., 0., .35]
trial.official = False
trial.active = True
_, actual_base = trial.posture()
standing = trial.alignment.reference_for(actual_base)
trial.q_target = standing.q
trial.r_target = standing.rotation
trial.reference = standing
full_weight = trial.balance.weight
initial_state = trial.joint_state()
measured = SimpleNamespace(quaternion=trial.data.qpos[3:7].copy(), q=initial_state[:,0],
                           dq=initial_state[:,1], gyro=trial.gyro())
trial.previous_target = np.clip(trial.balance.target(measured, standing.q, standing.rotation, 1.0),
                                *package.soft_limits.T)
phase = A076
phase_at = 0.
events = [dict(phase=A076, at_s=0.)]
origins = {A076: trial.data.site_xpos[feet, :2].copy()}
current_frame = dict(phase=A076, phase_frame=None, a483_frame=None, timeline_frame=None)
controls = []
window = deque(maxlen=round(3.0/period)+1)
windows = {}
policy = None
timeline = None
timeline_frame = -1
take_at = None
support_wait_at = None
support_waits = []
support_window_s = .24
support_window = deque(maxlen=round(support_window_s / period) + 1)
a_ready, x_ready = None, None
trigger_a = RemoteStart(MODEL_BUTTONS)
trigger_x = RemoteStart(R1X)
stop = None
issued = 0
was_complete = False
support = .20
unload_s = 2.
caps = 0

def change(next_phase, **facts):
    global phase, phase_at
    phase = next_phase
    phase_at = trial.t()
    window.clear()
    origins[phase] = trial.data.site_xpos[feet, :2].copy()
    event = dict(phase=phase, at_s=phase_at, **facts)
    events.append(event)
    print(json.dumps(event, ensure_ascii=False), flush=True)

def standing_check(state, base, gyro, loads):
    tilt = float(np.degrees(np.arccos(np.clip(base[2] @ standing.rotation[2], -1, 1))))
    if tilt > 8 or np.linalg.norm(gyro) > .30 or np.abs(state[:,1]).max() > .50 or loads.min() < 10:
        window.clear()
        return None
    window.append((trial.data.site_xpos[feet,:2].copy(), tilt, np.linalg.norm(gyro), np.abs(state[:,1]).max()))
    if len(window) != window.maxlen:
        return None
    pos = np.asarray([w[0] for w in window])
    drift = np.linalg.norm(pos-pos[0],axis=2).max(axis=0)
    if drift.max() > .010:
        return None
    return dict(window_s=3., feet_max_mm=(drift*1e3).tolist(), tilt_error_max_deg=max(x[1] for x in window),
                gyro_max_rad_s=max(x[2] for x in window), joint_speed_max_rad_s=max(x[3] for x in window))

def left_support_check(load, state, gyro, minimum_fraction):
    if (
        load[0] < minimum_fraction * full_weight or load[1] < 10
        or np.linalg.norm(gyro) > .30 or np.abs(state[:, 1]).max() > .50
    ):
        support_window.clear()
        return None
    support_window.append((trial.data.site_xpos[feet[0]].copy(), load.copy(), np.linalg.norm(gyro)))
    if len(support_window) < support_window.maxlen:
        return None
    positions = np.asarray([entry[0] for entry in support_window])
    travel = float(np.linalg.norm(positions - positions[0], axis=1).max())
    if travel > .003:
        return None
    return dict(window_s=support_window_s, minimum_left_load_N=minimum_fraction*full_weight,
                measured_min_foot_load_N=np.min([entry[1] for entry in support_window], axis=0).tolist(),
                maximum_left_foot_travel_mm=travel*1000,
                maximum_pelvis_angular_speed_rad_s=float(max(entry[2] for entry in support_window)))

trial.phase = A076
trial.sample()
trial.send(trial.active_frame())
try:
    with patch.object(robot,"monotonic_ns",trial.now):
        for _ in range(round(65/period)):
            state, base, gyro = package.validate_state(trial.latest()[0])
            load, _ = trial.contact()
            t, now = trial.t(), trial.now()
            if phase in (A076, TAKE, SUPPORTED):
                trial.fraction = support*float(smoothstep(t/3.0))
            elif phase == UNLOAD:
                trial.fraction = support*(1.0-float(smoothstep((t-phase_at)/unload_s)))
            else:
                trial.fraction = 0.0
            trial.balance.weight = full_weight*(1.0-trial.fraction)
            if phase == A076:
                error = float(np.abs(state[:,0]-standing.q).max())
                ready = t >= 3 and error < .15 and np.abs(state[:,1]).max() < .50 and load.min() >= 10
                a_ready = t if ready and a_ready is None else a_ready if ready else None
                if not ready:
                    trigger_a.reset()
                elif trigger_a.update(now, MODEL_BUTTONS if t>a_ready else 0):
                    take_at = t
                    policy = robot.StandingPlan(package, trial.frame, state, base, reference=standing)
                    change(TAKE, joint_error_rad=error)
                if phase == A076 and t > 9:
                    raise RuntimeError("A076 尚未满足 R1+A 接手条件")
            if phase == TAKE and round((t-take_at)/period) >= policy.handover_steps:
                change(SUPPORTED)
            if phase == SUPPORTED:
                good = standing_check(state, base, gyro, load)
                if good:
                    windows[SUPPORTED] = good
                    change(UNLOAD)
                elif t-phase_at > 15:
                    raise RuntimeError("A076 轻承托阶段未通过三秒模型站稳检查")
            if phase == UNLOAD and t-phase_at >= unload_s:
                trial.fraction = 0.0
                change(FREE)
            if phase == FREE:
                good = standing_check(state, base, gyro, load)
                if good is None:
                    x_ready = None
                    trigger_x.reset()
                else:
                    x_ready = t if x_ready is None else x_ready
                    if trigger_x.update(now, R1X if t>x_ready else 0):
                        windows[FREE] = good
                        timeline = ContactReference(
                            package, controller, feet, standing,
                            trial.data.site_xpos[feet, :2].mean(axis=0), source, out / "reference.npz",
                            first_swing=("left", "right").index(args.first_swing),
                            step_height=args.step_height, swing_time=args.swing_time,
                            transfer_time=args.transfer_time, body_drop=args.body_drop,
                            transfer_fraction=args.transfer_fraction,
                            settle_second_step=args.settle_second_step,
                            right_swing_height=args.right_swing_height,
                        )
                        policy.reference = timeline
                        change(BRIDGE, frames_before_a483=timeline.to_frames, original_a483_frames=frame_count)
                if phase == FREE and t-phase_at > 18:
                    raise RuntimeError("A076 零承托阶段未通过三秒模型站稳检查")
            a483_index = None
            seq_idx = None
            if timeline is not None:
                seq_idx = min(timeline_frame + 1, len(timeline.qs)-1)
                if timeline.preview_until == timeline_frame:
                    if support_wait_at is None:
                        support_wait_at = t
                        support_window.clear()
                    name, fraction = timeline.confirm_support[timeline_frame]
                    good = left_support_check(load, state, gyro, fraction)
                    if good is None:
                        seq_idx = timeline_frame
                        if t - support_wait_at > 4:
                            support_waits.append(dict(
                                name=name, reference_frame=timeline_frame+1, checked_at_s=t,
                                duration_s=t-support_wait_at, confirmed=False,
                                minimum_left_load_N=fraction*full_weight, foot_load_N=load.tolist(),
                                pelvis_angular_speed_rad_s=float(np.linalg.norm(gyro)),
                                maximum_joint_speed_rad_s=float(np.abs(state[:, 1]).max()),
                            ))
                            raise RuntimeError(f"{name}确认等待 4 秒，当前左/右脚承重 {load[0]:.1f}/{load[1]:.1f} 牛")
                    else:
                        record = dict(name=name, reference_frame=timeline_frame+1, checked_at_s=t,
                                      duration_s=t-support_wait_at, confirmed=True, **good)
                        support_waits.append(record)
                        print(json.dumps(record, ensure_ascii=False), flush=True)
                        timeline.preview_until = next(
                            (index for index in timeline.confirm_support if index > timeline_frame), None
                        )
                        support_wait_at = None
                timeline_frame = seq_idx
                timeline.frame = seq_idx
                if seq_idx == timeline.to_frames:
                    change(PLAY, bridge_ended_at_first_frame=True)
                if timeline.to_frames <= seq_idx < timeline.back_start:
                    a483_index = seq_idx-timeline.to_frames
                if seq_idx == timeline.back_start:
                    change(RETURN, original_frames_sent=issued)
                if seq_idx == len(timeline.qs)-1 and phase == RETURN:
                    change(HOLD)
            if phase == HOLD:
                good = standing_check(state, base, gyro, load)
                if good:
                    windows[HOLD] = good
                    was_complete = True
                    break
                if t - phase_at > 10:
                    raise RuntimeError("返回 A076 后未通过三秒模型站稳检查")
            phase_frame = round((t-phase_at)/period)+1
            current_frame = dict(phase=phase, phase_frame=phase_frame,
                                 a483_frame=None if a483_index is None else a483_index+1,
                                 timeline_frame=None if seq_idx is None else seq_idx+1)
            if policy is None:
                frame = trial.active_frame(state)
            else:
                if phase == TAKE:
                    policy.original = trial.active_frame(state)
                    step = round((t-take_at)/period)
                else:
                    step = policy.handover_steps
                frame = policy.command(step,state,base,gyro,infer=package.infer)
                unclamped=frame[:,2:5].copy()
                robot.limit_estimated_torque(frame,state,package.torque_limits)
                caps += int(not np.array_equal(frame[:,2:5],unclamped))
                package.validate_frame(frame,state)
                trial.reference = policy.reference
            trial.send(frame)
            trial.phase = phase
            controls.append((t,phase_frame,a483_index if a483_index is not None else -1,
                             seq_idx if seq_idx is not None else -1, frame.copy()))
            if a483_index is not None:
                issued += 1
            trial.wait_until(now+period_ns)
except (RuntimeError, ValueError, AssertionError) as exc:
    state = trial.joint_state()
    q, r = trial.posture()
    dq = np.abs(state[:,1])
    i = int(dq.argmax())
    normal, _ = trial.contact()
    applied = next((row for row in reversed(controls) if row[3] >= 0), None)
    last_index = None if applied is None else applied[3]
    if last_index is not None:
        current_frame.update(last_sent_timeline_frame=last_index+1,
                             reference_subphase=str(timeline.stage[last_index]),
                             planned_support_side=int(timeline.support[last_index]),
                             planned_feet_xyz_m=timeline.planned_feet[last_index].tolist())
    current_frame.update(feet_xyz_m=trial.data.site_xpos[feet].tolist(),
                         pelvis_xyz_m=trial.data.qpos[:3].tolist(),
                         pelvis_speed_rad_s=float(np.linalg.norm(trial.gyro())))
    previous = [row for row in trial.trace.rows if row[0] <= trial.t() and row[0] >= trial.t()-.24]
    stop = dict(reason=str(exc), time_s=trial.t(), phase_elapsed_s=trial.t()-phase_at,
                **current_frame, fastest_joint=NAMES[i], fastest_rad_s=float(state[i,1]),
                pelvis_tilt_deg=float(np.rad2deg(np.arccos(np.clip(r[2,2],-1,1)))),
                contact_N=normal.tolist(),
                recent_feedback=[dict(t=sample[0],gyro=sample[9],joint_speed=sample[10])
                                 for sample in previous[::10]])
names = np.asarray([row[1] for row in trial.trace.rows])
rows = np.asarray([[row[0], *row[2:]] for row in trial.trace.rows])
stats = {}
for name in dict.fromkeys(names):
    values = rows[names == name]
    xy = values[:, 12:18].reshape(-1,2,3)[:,:,:2]
    move = np.linalg.norm(xy-origins[name],axis=2)*1000
    stats[name] = dict(start_s=float(values[0,0]),end_s=float(values[-1,0]),
                       peak_pelvis_tilt_deg=float(values[:,5].max()),peak_pelvis_speed_rad_s=float(values[:,8].max()),
                       peak_joint_speed_rad_s=float(values[:,9].max()),
                       peak_feet_shift_from_phase_start_mm=move.max(axis=0).tolist(),
                       net_feet_xy_shift_mm=((xy[-1]-origins[name])*1000).tolist(),
                       min_foot_load_N=values[:,2:4].min(axis=0).tolist())
report=dict(clip="high_button_push_001__A483",model_round=76000,source=str(source),starting_a076=str(initial_trace),
            reference_frame_rate=fps, original_motion_frames=frame_count, original_motion_frames_issued=issued,
            reference_design=dict(first_swing=args.first_swing, step_height_m=args.step_height,
                                  swing_s=args.swing_time, transfer_s=args.transfer_time,
                                  pelvis_drop_m=args.body_drop, transfer_fraction=args.transfer_fraction,
                                  settle_second_step=args.settle_second_step,
                                  right_swing_height_m=args.right_swing_height if args.settle_second_step else None),
            transition_frames_before_a483=None if timeline is None else timeline.to_frames,
            timeline_frames=None if timeline is None else len(timeline.qs),
            support_fraction_at_takeover=support,unload_s=unload_s,foot_friction=.6,noslip=10,ground_friction=1.0,
            guards=dict(max_tilt_deg=15,max_pelvis_speed_rad_s=2,max_joint_speed_rad_s=3,
                        max_target_rate_rad_s=2,standing_window_s=3),
            events=events,standing_windows=windows,left_support_waits=support_waits,
            phases=stats,stop=stop,completed=was_complete,
            torque_capped_frames=caps,elapsed_s=trial.t())
(out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+chr(10))
np.savez_compressed(out/"trace.npz",samples=rows,phases=names,qpos=np.asarray(trial.trace.positions),
                    controls=np.asarray([row[:4] for row in controls]),
                    motor_frames=np.asarray([row[4] for row in controls]))
print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
print(out,flush=True)
