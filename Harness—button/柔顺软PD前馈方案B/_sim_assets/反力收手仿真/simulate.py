from pathlib import Path
import argparse, sys, json
from types import SimpleNamespace

import numpy as np
import mujoco
from onnx.reference import ReferenceEvaluator
from scipy.spatial.transform import Rotation

parser = argparse.ArgumentParser(
    description="用 19:51 记录重现 MuJoCo 前推和反力触发收手"
)
parser.add_argument(
    "--workspace", type=Path, default=Path.cwd(), help="SuperMimic_ws 工作目录"
)
parser.add_argument(
    "--fixture",
    choices=["cap", "wall", "air"],
    default="cap",
    help="弹簧键帽、硬墙或空推",
)
parser.add_argument(
    "--threshold-n", type=float, default=5.0, help="仅用于仿真的 X 向反力试验值，单位牛"
)
args = parser.parse_args()
if not np.isfinite(args.threshold_n) or args.threshold_n <= 0:
    parser.error("试验值应是有限正数")
ROOT = args.workspace.resolve()
here = Path(__file__).resolve().parent
review = here / "controller"
sys.path[:0] = [
    str(review),
    str(review / "motion/G1_work"),
    str(ROOT / "G1_work"),
    str(ROOT / "supermimic-main/src"),
    str(ROOT / "mjlab_research/src"),
]
from standing_handover import simulate as scene
from reaction import PushReaction
from return_profile import ContactReturn
from standing_handover_fixed import a483
from standing_handover_fixed.robot_standing import StandingPlan, predicted_torque
from standing_handover_fixed.geometry import rotation
from standing_handover_fixed.a483_reach import RIGHT_ARM_JOINTS, right_hand_endpoint
from button_deployment.__main__ import BUNDLE, LIMITS, load_calibrated_clip

f = np.load(here / "trial.npz", allow_pickle=False)
course = json.loads(str(f["course"]))
profile = {k: f[k] for k in ("position", "blend", "body", "base", "feedback")}
profile["staged_approach"] = course
pkg = a483.A483Package(BUNDLE, LIMITS)
entry, clip, ref = load_calibrated_clip(pkg, str(f["reference"].item()))


def add_fixture(spec):
    body = spec.worldbody.add_body(name="target_support", mocap=True)
    z = f["target"][2]
    geom = mujoco.mjtGeom
    thick = 0.02
    half_h = (z - 0.033) / 2
    if args.fixture == "wall":
        body.add_geom(
            name="test_wall",
            type=geom.mjGEOM_BOX,
            pos=[0.02, 0, 0],
            size=[0.02, 0.20, 0.34],
            rgba=[0.5, 0.5, 0.5, 1],
            contype=1,
            conaffinity=1,
        )
    body.add_geom(
        name="pole",
        type=geom.mjGEOM_BOX,
        pos=[thick, 0, half_h - z],
        size=[thick, 0.018, half_h],
        rgba=[0.25, 0.32, 0.37, 1],
        contype=1,
        conaffinity=1,
    )
    body.add_geom(
        name="stand_base",
        type=geom.mjGEOM_BOX,
        pos=[0.03, 0, 0.008 - z],
        size=[0.082, 0.068, 0.008],
        rgba=[0.19, 0.26, 0.30, 1],
        contype=1,
        conaffinity=1,
    )
    body.add_geom(
        name="button_mount",
        type=geom.mjGEOM_CYLINDER,
        zaxis=[1, 0, 0],
        pos=[0.035, 0, 0],
        size=[0.037, 0.01, 0],
        rgba=[0.48, 0.52, 0.55, 1],
        contype=1,
        conaffinity=1,
    )
    slider = body.add_body(name="button", pos=[0.005, 0, 0])
    slider.add_joint(
        name="travel",
        type=mujoco.mjtJoint.mjJNT_SLIDE,
        axis=[1, 0, 0],
        limited=True,
        range=[0, 0.02],
        stiffness=350,
        damping=5,
    )
    slider.add_geom(
        name="cap",
        type=geom.mjGEOM_CYLINDER,
        zaxis=[1, 0, 0],
        size=[0.03, 0.005, 0],
        mass=0.045,
        rgba=[0.06, 0.43, 0.85, 1],
        contype=1,
        conaffinity=1,
    )
    for key in spec.keys:
        key.qpos = [*key.qpos, 0.0]
    spec.visual.global_.offwidth = 1024
    spec.visual.global_.offheight = 720


def simulate():
    _, ctrl, feet, _, _ = scene.build_scene(add_fixture)
    m = ctrl.model
    m.opt.noslip_iterations = 10
    mode = np.ones(29)
    logged = json.loads((here / "start.json").read_text())
    assert len(logged) == 32 and logged[-1]["phase"] == a483.READY
    prev = logged[-1]
    initial = np.asarray(prev["state"])
    data = scene.initialize(
        m,
        ctrl,
        set.union(*ctrl.foot_geoms),
        dict(
            joint_position_rad=initial[:, 0],
            joint_velocity_rad_s=initial[:, 1],
            pelvis_quaternion_wxyz=prev["quaternion_wxyz"],
        ),
    )
    yaw = course["anchor_yaw"]
    anchor_rot = Rotation.from_euler("z", yaw)
    # 键帽正面与竖杆前面共面，世界坐标以双足中点为地面原点。
    center = data.site_xpos[feet, :2].mean(axis=0)
    pedestal = np.r_[center, 0.0] + anchor_rot.apply(f["target"])
    mocap = m.body("target_support").mocapid.item()
    data.mocap_pos[mocap] = pedestal
    data.mocap_quat[mocap] = anchor_rot.as_quat(scalar_first=True)
    mujoco.mj_forward(m, data)
    pkg.session = ReferenceEvaluator(
        str(ROOT / "checkpoint_test/motion-10frames-round-084000/policy_motion.onnx")
    )
    trial = a483.A483Trial(pkg, clip, repeat=True, live_target=True)
    measured = scene.joint_feedback(ctrl, data, mode)
    stand = trial.reference_for(f["base0"])
    plan = StandingPlan(
        pkg, np.array(prev["command"]), measured, f["base0"], reference=stand
    )
    trial.begin(plan, SimpleNamespace(remote=lambda: (0, 0, False)), 0)
    trial._align_heading(f["base0"])
    clip.joints = f["joints"]
    trial.handover_ns = 0
    trial.phase = a483.PLAY
    plan.reference = clip
    monitor = ContactReturn(
        profile, len(clip.joints), pkg.motor, args.threshold_n, approach_ticks=4
    )
    trial._play_press = monitor
    geometry = trial._play_press.geometry
    fromworld = trial._play_press.from_world
    trial._play_gravity_torque_nm = np.zeros((len(clip.joints), 29))
    indices = [a483.NAMES.index(str(name)) for name in f["gravity_names"]]
    trial._play_gravity_torque_nm[:, indices] = f["gravity"]
    for row in logged:
        s = np.array(row["state"])
        plan.control.observe(
            s[:, 0],
            s[:, 1],
            rotation(row["quaternion_wxyz"]),
            np.array(row["gyroscope_rad_s"]),
        )
        plan.control.record_position_target(np.asarray(row["command"])[:, 0])
    pkg.motor.previous = np.array(prev["command"])[:, 0].copy()
    plan.anchor = pkg.geometry.separation(initial[:, 0], rotation(data.qpos[3:7]))
    effort = PushReaction(yaw, pkg.dt)
    trace = []
    case = args.fixture
    if case == "air":
        data.mocap_pos[mocap] += anchor_rot.apply([1.0, 0.0, 0.0])
        mujoco.mj_forward(m, data)
    torque_samples = []
    surfaces = {m.geom(n).id for n in ("pole", "stand_base", "button_mount")}
    cap = m.geom("cap").id
    if case == "wall":
        surfaces.add(m.geom("test_wall").id)
        for name in ("pole", "cap", "button_mount"):
            idx = m.geom(name).id
            m.geom_contype[idx] = 0
            m.geom_conaffinity[idx] = 0
    hand = m.geom("robot/right_hand_collision").id
    touch = []
    peak_slide = 0.0
    maxdq = np.zeros(29)
    poses = []
    steps = []
    messages = []
    tips = []
    gaps = []
    contacts = []
    phases = []
    samples = []
    stat = ""
    consecutive = 0
    previous = -1
    hold_after = 0
    for tick in range(2000):
        t = round(tick * pkg.dt * 1e9)
        state = scene.joint_feedback(ctrl, data, mode)
        base = rotation(data.qpos[3:7])
        gyro = data.sensor(ctrl.gyro).data.copy()
        feedback = state.copy()
        if torque_samples:
            feedback[:, 2] = np.mean(torque_samples, axis=0)
        torque_samples.clear()
        estimate = effort.estimate(feedback, base, gyro)
        if trial.phase == a483.PLAY and tick > 0:
            monitor.take_sample(trial.step, state, estimate, tick)
        metrics = (
            {}
            if tick == 0
            else trial.update(
                state,
                base,
                gyro,
                t,
                foot_separation=data.site_xpos[feet[0]] - data.site_xpos[feet[1]],
            )
        )
        step = trial.step if trial.phase == a483.PLAY else 229
        tip, front = geometry.measure(state[:, 0], fromworld @ base)
        trace.append([tick, step + 1, estimate, *state[RIGHT_ARM_JOINTS, 2].tolist()])
        wait = metrics.get("press_wait", "")
        phases.append(trial.phase)
        poses.append(data.qpos.copy())
        steps.append(step)
        messages.append(wait)
        tips.append(tip)
        gaps.append(f["target"][0] - front)
        contact_names = [{m.geom(int(g)).name for g in c.geom} for c in data.contact]
        contacts.append(
            [
                any(
                    "cap" in v and "robot/right_hand_collision" in v
                    for v in contact_names
                ),
                any(
                    "pole" in v and any(x.startswith("robot/right_") for x in v)
                    for v in contact_names
                ),
            ]
        )
        consecutive = consecutive + 1 if wait and step == previous else 0
        previous = step
        if consecutive >= 600 and np.max(np.ptp(tips[-100:], axis=0)) < 0.0002:
            stat = "同一参考帧持续等待 12 秒，手端已稳定，结束仿真观察"
            break
        if step == 229:
            hold_after += 1
            if trial.phase == a483.FIXED_STAND_VERIFIED:
                stat = "完成 229 帧并收手"
                break
        try:
            command = trial.command(state, base, gyro, t, infer=pkg.infer)
            trial.target_written(trial.phase, trial.step, t)
            for j in range(round(pkg.dt / m.opt.timestep)):
                state = scene.joint_feedback(ctrl, data, mode)
                for contact in data.contact:
                    pair = set(contact.geom)
                    if (pair & surfaces or cap in pair) and any(
                        m.geom(int(g)).name.startswith("robot/") for g in pair
                    ):
                        touch.append(
                            (
                                tick,
                                step,
                                j,
                                m.geom(contact.geom1).name,
                                m.geom(contact.geom2).name,
                            )
                        )
                slide = float(data.qpos[m.joint("travel").qposadr.item()])
                reaction = 0.0
                for cidx, c in enumerate(data.contact):
                    if hand in c.geom and (set(c.geom) & (surfaces | {cap})):
                        wrench = np.zeros(6)
                        mujoco.mj_contactForce(m, data, cidx, wrench)
                        vector = c.frame.reshape(3, 3).T @ wrench[:3]
                        reaction += float(anchor_rot.inv().apply(vector)[0]) * (
                            1 if c.geom[0] == hand else -1
                        )
                point = anchor_rot.inv().apply(
                    right_hand_endpoint(m, data, hand) - pedestal
                )
                samples.append(
                    [
                        tick,
                        j,
                        step,
                        *point,
                        slide,
                        any(set(c.geom) == {cap, hand} for c in data.contact),
                        reaction,
                    ]
                )
                peak_slide = max(peak_slide, slide)
                problem = pkg.motor.check_feedback(
                    state[:, 0], state[:, 1], state[:, 2], data.xmat[ctrl.anchor, 8]
                )
                maxdq = np.maximum(maxdq, np.abs(state[:, 1]))
                if problem:
                    print(
                        "substep",
                        j,
                        "time",
                        data.time,
                        "top feedback",
                        [
                            (
                                a483.NAMES[k],
                                round(state[k, 1], 4),
                                round(state[k, 0], 4),
                                round(command[k, 0], 4),
                            )
                            for k in np.argsort(-abs(state[:, 1]))[:5]
                        ],
                    )
                    raise RuntimeError(problem)
                pkg.validate_frame(command, state)
                data.ctrl[ctrl.ctrl] = predicted_torque(command, state)
                mujoco.mj_step(m, data)
                torque_samples.append(data.actuator_force[ctrl.ctrl].copy())
            mujoco.mj_forward(m, data)
        except (RuntimeError, ValueError) as e:
            stat = "控制检查结束本轮：" + str(e)
            break
    if not stat:
        stat = "观察至 40 秒"
    samples = np.asarray(samples)
    active = np.asarray(trace)
    active = active[
        (active[:, 1] > course["steps"][1] + 1)
        & (active[:, 1] <= course["steps"][3] + 1 - entry.clearance_hold * 2)
    ]
    event = monitor.trigger
    summary = {
        "场景": case,
        "仿真反力试验值_牛": args.threshold_n,
        "结束状态": stat,
        "收手触发": None
        if event is None
        else {
            "仿真秒": event[0] * pkg.dt,
            "参考帧": event[1],
            "力矩估算反力_牛": event[2],
        },
        "接触对象": sorted(
            {x for row in touch for x in row[3:] if not x.startswith("robot/")}
        ),
        "仿真接触反力峰值_牛": float(samples[:, 8].max()),
        "键帽压入峰值_毫米": peak_slide * 1000,
    }
    if event is not None:
        after = samples[samples[:, 0] >= event[0], 3]
        summary["触发后继续前移_毫米"] = float(1000 * (after.max() - after[0]))
    else:
        summary["前推与保持时估算反力峰值_牛"] = float(active[:, 2].max())
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    simulate()
