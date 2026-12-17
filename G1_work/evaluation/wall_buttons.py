"""用纯动作权重在同一面墙前执行行走、停稳和指定高度按键。"""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
import torch

from deploy.play_official_comparison import GROUPS, REPORTS, ROOT, use_official_sources
from deploy.run_motion import MotionController, Reference, rotation


REFS = ROOT / "runs/bones-seed-paper-129514-20261127/references"
WALK = "220720/walk_forward_stop_003__A029"
# 世界坐标，单位米。行走示范末帧的骨盆投影位于原点。
WALL_X, WALL_HALF_WIDTH, FACE_X = 0.465, 0.68, 0.405
PADS = {
    "low":    (-0.150, 0.43, "231019/low_button_under_push_001__A485"),
    "middle": (-0.055, 0.81, "231019/mid_button_push_002__A484"),
    "high":   (-0.010, 1.36, "231018/high_button_push_001__A480"),
}
RADIUS, HALF_THICKNESS, TRAVEL = 0.03, 0.005, 0.02
TRIGGER, RELEASE = 0.006, 0.002
PRESS_HOLD = 0.04
DT = 0.02
TURN = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])


def add_wall(spec, *, pads=PADS, wall_x=WALL_X, movable_buttons=False):
    face_x = wall_x - (WALL_X - FACE_X)
    spec.worldbody.add_geom(name="wall", type=mujoco.mjtGeom.mjGEOM_BOX,
                            pos=[wall_x + 0.045, 0, 0.85], size=[0.045, WALL_HALF_WIDTH, 0.85],
                            rgba=[0.46, 0.56, 0.63, 1], contype=1, conaffinity=1)
    for name, (y, z, _) in pads.items():
        mount = spec.worldbody.add_body(name=f"{name}_frame", mocap=True) if movable_buttons else spec.worldbody
        body = mount.add_body(name=name, pos=[face_x + HALF_THICKNESS, y, z])
        body.add_joint(name=name, type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[1, 0, 0],
                       limited=True, range=[0, TRAVEL], stiffness=350, damping=5)
        body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_CYLINDER, zaxis=[1, 0, 0],
                      size=[RADIUS, HALF_THICKNESS, 0], mass=0.045, rgba=[0.94, 0.035, 0.03, 1],
                      contype=1, conaffinity=1)
        # 固定轴座连接墙和键帽，只绘制轴座，碰撞由墙和键帽负责。
        body_base = (wall_x + face_x + 2 * HALF_THICKNESS) / 2
        mount.add_geom(name=f"{name}_mount", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                       pos=[body_base, y, z], zaxis=[1, 0, 0],
                       size=[RADIUS * 0.8, wall_x - body_base, 0],
                       rgba=[0.21, 0.24, 0.26, 1], contype=0, conaffinity=0)
    for key in spec.keys:
        key.qpos = [*key.qpos, *np.zeros(len(pads))]


def setup(scene_fixture=add_wall):
    from mjlab.scene import Scene
    from supermimic.models import MultiEncoderAE
    from supermimic.representations import GOAL_FRAME_STRIDE, NUM_GOAL_FRAMES, GenCoordRepresentation
    from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg
    from supermimic.tasks.task_spec import resolve_task_specs
    from training.backpack_task import backpack_env_cfg

    comparison = json.loads((REPORTS / "comparison.json").read_text())
    best, exp = comparison["best_overall"], comparison["conditions"]
    if (best["group"], best["step"], exp["actor_obs"], exp["observation_history_frames"]) != (
        GROUPS[0], 140000, "rep_state", 1
    ):
        raise ValueError("纯动作权重的选点记录已改变")
    control = json.loads((ROOT / "configs/robot/g1_backpack_control_contract.json").read_text())
    rows = control["joints"]
    names = [r["joint_name"] for r in rows]
    offset = [r["nominal_action_offset_rad"] for r in rows]
    layout = dict(action_offset=offset, action_scale=[r["action_scale_rad"] for r in rows],
                  joint_names=names, anchor="pelvis", goal_reference_frames=NUM_GOAL_FRAMES,
                  goal_reference_stride=GOAL_FRAME_STRIDE)
    cfg = backpack_env_cfg(ROOT.parent / "g1_backpack_mjlab/xmls/g1.xml")
    cfg.scene.spec_fn = scene_fixture
    model = Scene(cfg.scene, "cpu").compile()
    cfg.sim.mujoco.apply(model)
    model.opt.iterations = exp["mujoco_solver"]["iterations"]
    model.opt.ls_iterations = exp["mujoco_solver"]["ls_iterations"]
    if not np.isclose(model.opt.timestep * cfg.decimation, DT):
        raise ValueError("仿真步长与参考动作帧率不符")
    rep = GenCoordRepresentation(len(rows), torch.tensor(offset))
    train = SuperMimicRunnerCfg(slot_mix=exp["training_slot_mix"][GROUPS[0]])
    actor = MultiEncoderAE(
        rep.rep_state_dim, len(rows), resolve_task_specs(train.tasks, rep, control["observation_widths"]["goal"], "cpu"),
        train.slot_mix, latent_dim=train.latent_dim, hidden_dims=train.actor_hidden_dims,
        latent_bc_weight=train.latent_bc_weight, history_length=train.history_length,
    )
    actor.load_state_dict(torch.load(REPORTS / "actor-best.pt", weights_only=True, map_location="cpu"), strict=True)
    config = dict(layout=layout, control=control, encoder_bias_rad=np.zeros(len(rows)),
                  default_joint_position_rad=offset, default_joint_velocity_rad_s=np.zeros(len(rows)))
    c = MotionController(ROOT, config, model, actor.eval())
    for row in rows:
        joint = model.joint("robot/" + row["joint_name"])
        actuator = model.actuator(row["actuator_name"])
        if (joint.qposadr.item(), joint.dofadr.item(), actuator.id, model.actuator_trnid[actuator.id, 0]) != (
            row["qpos_index"], row["qvel_index"], row["actuator_ctrl_index"], joint.id
        ):
            raise ValueError(f"关节或驱动器排列变化 {joint.name}")
    np.testing.assert_allclose(model.key("init_state").qpos[c.qpos], c.offset, atol=1e-6)
    for feet in c.foot_geoms:
        model.geom_friction[list(feet), 0] = exp["foot_friction"]

    refs = {}
    for key, stem in [("walk", WALK), *((k, v[2]) for k, v in PADS.items())]:
        path = REFS / (stem + ".npz")
        with np.load(path, allow_pickle=False) as source:
            if source["fps"].item() != 50 or source["joint_names"].tolist() != names:
                raise ValueError(f"动作格式不匹配 {path}")
            frames = len(source["joint_pos"])
        refs[key] = Reference(REFS, {"file": path, "frames": frames}, layout)
        if key == "low":
            ref = refs[key]
            angle = -np.arctan2(ref.rotations[0, 1, 0], ref.rotations[0, 0, 0])
            quaternion = np.array([np.cos(angle/2), 0., 0., np.sin(angle/2)])
            turn = rotation(quaternion)
            ref.pose[:, :3] = ref.pose[:, :3] @ turn.T
            ref.rotations = turn @ ref.rotations
            for pose in ref.pose:
                rotated = np.empty(4)
                mujoco.mju_mulQuat(rotated, quaternion, pose[3:7].astype(float))
                pose[3:7] = rotated
            ref.root_velocity[:3] = turn @ ref.root_velocity[:3]
    return c, rep, refs, cfg.decimation


def load_motion_actor(checkpoint, controller, representation):
    """按保存配置加载动作分支，保留各权重自己的观测格式。"""
    from types import SimpleNamespace
    from supermimic.runners.run_config import load_runner_cfg
    from supermimic.runners.supermimic_runner import build_actor

    checkpoint = Path(checkpoint).resolve(strict=True)
    config_path = checkpoint / "metadata.json"
    if not config_path.is_file():
        config_path = checkpoint / "configuration.json"
    metadata = json.loads(config_path.read_text())
    cfg = load_runner_cfg({"runner_cfg": metadata["runner"]})
    wm = SimpleNamespace(representation=representation, num_actions=len(controller.qpos),
                         num_goals=controller.config["control"]["observation_widths"]["goal"])
    actor = build_actor(cfg, wm, "cpu")
    actor.load_state_dict(torch.load(checkpoint / "actor.pt", map_location="cpu", weights_only=True), strict=True)
    actor.set_slot_mix({"motion": 1., "velocity": 0.})
    return actor.eval()


class MotionDriver:
    """每个回合持有自己的身体观测历史和上一帧动作。"""
    def __init__(self, controller, representation):
        self.c, self.rep = controller, representation
        self.history = None
        self.previous = np.zeros(len(controller.qpos), dtype=np.float32)

    @torch.inference_mode()
    def action(self, data, goal):
        from evaluation.walk_stop import full_state
        from supermimic.tasks.task_spec import build_actor_obs_td

        actor = self.c.session
        if actor.obs_dim == self.rep.rep_state_dim:
            sensor = self.rep.represent(torch.tensor(full_state(self.c, data)[None], dtype=torch.float32))[0]
        else:
            sensor = torch.from_numpy(self.c.sensor(data, rotation(data.qpos[3:7]), self.previous))
        if sensor.numel() != actor.obs_dim:
            raise ValueError("模型观测维度与机器人状态构造存在差异")
        if self.history is None:
            self.history = sensor.repeat(actor.history_length, 1)
        else:
            self.history = torch.cat((self.history[1:], sensor[None]), dim=0)
        result = actor(build_actor_obs_td({"motion": torch.as_tensor(goal[None], dtype=torch.float32)},
                                          self.history[None]))[0].numpy()
        if result.shape != self.previous.shape or not np.isfinite(result).all():
            raise ValueError("模型输出的关节动作异常")
        self.previous = result.copy()
        return result


def initial_state(c, ref, walking, side_offset):
    d = c.reset(ref)
    if walking:
        # 只在开局放置机器人。旋转整段行走的参考朝向，使其面向墙。
        d.qpos[:2] = (TURN[:2, :2] @ (ref.pose[0, :2] - ref.pose[-1, :2]))
        q = np.array([np.sqrt(0.5), 0, 0, np.sqrt(0.5)])
        mujoco.mju_mulQuat(d.qpos[3:7], q, ref.pose[0, 3:7].astype(float))
        d.qvel[:3] = TURN @ ref.root_velocity[:3]
    else:
        d.qpos[:2] = 0
    d.qpos[1] += side_offset
    mujoco.mj_forward(c.model, d)
    return d


def contact_forces(model, data, pads, hand, wall):
    force = np.empty(6)
    intended, other = np.zeros(len(pads)), np.zeros(len(pads))
    wall_force = 0.
    for i, hit in enumerate(data.contact):
        a, b = map(int, hit.geom)
        if wall not in (a, b) and a not in pads and b not in pads:
            continue
        mujoco.mj_contactForce(model, data, i, force)
        if wall in (a, b):
            wall_force += force[0]
        else:
            pad, robot = (a, b) if a in pads else (b, a)
            (intended if robot == hand else other)[pads[pad]] += force[0]
    return intended, other, wall_force


def consecutive(mask, count):
    if len(mask) < count:
        return np.array([], dtype=int)
    return np.flatnonzero(np.convolve(mask.astype(int), np.ones(count, dtype=int), "valid") == count)


def score_button(travel, forces, other, active, index, dt, names=tuple(PADS)):
    hand = forces[:, index] > 0.001
    steps = round(PRESS_HOLD / dt)
    fired = consecutive(active & hand & (travel[:, index] >= TRIGGER), steps)
    wrong = [name for i, name in enumerate(names) if np.any(
        (travel[:, i] >= TRIGGER) & ((i != index) | ~active | (other[:, i] > 0.001)))]
    tail = round(0.1 / dt)
    released = bool(len(fired) and len(travel) - tail >= fired[-1] + steps
                    and np.all(np.abs(travel[-tail:, index]) <= RELEASE) and not hand[-tail:].any())
    return (float(fired[0]+steps)*dt if len(fired) else None), wrong, released


@torch.inference_mode()
def trial(c, rep, refs, decimation, target, walking, side_offset, output):
    model = c.model
    approach, press = refs["walk"], refs[target]
    d = initial_state(c, approach if walking else press, walking, side_offset)
    driver = MotionDriver(c, rep)
    hand = model.geom("robot/right_hand_collision").id
    pads = {model.geom(name).id: i for i, name in enumerate(PADS)}
    pad = model.geom(target).id
    slider = [model.joint(name).qposadr.item() for name in PADS]
    wall = model.geom("wall").id
    poses, phases, speeds, gaps, samples = [d.qpos.copy()], [], [], [], []
    switch = None if walking else 0
    stop = None
    outcome = "动作结束"
    max_walk = len(approach.pose) + 50 if walking else 0
    for t in range(max_walk + len(press.pose)):
        if walking and switch is None and t >= len(approach.pose):
            distance = WALL_X - d.qpos[0]
            if (0.2 <= distance <= 0.7 and abs(d.qpos[1]) <= WALL_HALF_WIDTH
                    and max(speeds[-25:]) < 0.1 and d.qpos[2] > 0.55):
                switch = t
                stop = dict(xy_m=d.qpos[:2].tolist(), wall_distance_m=distance,
                            max_speed_last_half_second_m_s=max(speeds[-25:]))
            elif t == max_walk:
                outcome = "走停未达到切换条件"
                break
        pressing = switch is not None
        frame = t - switch if pressing else min(t, len(approach.pose) - 1)
        if pressing and frame == len(press.pose):
            break
        base = rotation(d.qpos[3:7])
        goal = press.goal(frame, base) if pressing else approach.goal(frame, TURN.T @ base)
        action = driver.action(d, goal)
        d.ctrl[c.ctrl] = c.offset + c.scale * action
        for _ in range(decimation):
            mujoco.mj_step(model, d)
            mujoco.mj_forward(model, d)
            forces, others, wall_force = contact_forces(model, d, pads, hand, wall)
            samples.append(np.r_[d.qpos[slider], forces, others, wall_force])
        if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
            raise ValueError("仿真状态含有非有限值")
        poses.append(d.qpos.copy())
        phases.append(pressing)
        speeds.append(float(np.linalg.norm(d.qvel[:2])))
        gaps.append(mujoco.mj_geomDistance(model, d, hand, pad, 10., None))
        if d.qpos[2] < 0.20 or rotation(d.qpos[3:7])[2, 2] < 0.5:
            outcome = "跌倒"
            break

    poses, phases, speeds, samples, gaps = map(np.asarray, (poses, phases, speeds, samples, gaps))
    n = len(PADS)
    travel, force, other = samples[:, :n], samples[:, n:2*n], samples[:, 2*n:3*n]
    active = np.repeat(phases, decimation)
    index = pads[pad]
    trigger_s, wrong, released = score_button(travel, force, other, active, index, model.opt.timestep)
    standing = bool(len(speeds) >= 25 and max(speeds[-25:]) < 0.1 and poses[-1, 2] > 0.55)
    success = bool(outcome == "动作结束" and released and standing and not wrong)
    title = f"{'walk' if walking else 'standing'}-{target}-{round(side_offset*100):+d}cm"
    np.savez_compressed(output / f"{title}.npz", qpos=poses, press_phase=phases, planar_speed=speeds,
                        right_hand_gap=gaps, travel=travel, hand_force=force, other_force=other,
                        wall_force=samples[:, -1])
    return dict(trial=title, target=target, start_y_offset_m=side_offset, walk=walking, stop=stop,
                forward_m=float(poses[-1 if switch is None else switch, 0] - poses[0, 0]),
                switch_s=None if switch is None else switch * DT, end=outcome, seconds=len(phases)*DT,
                min_press_phase_hand_gap_m=float(gaps[phases].min()) if phases.any() else None,
                peak_hand_force_n=force[:, index].max(), max_target_travel_m=travel[:, index].max(),
                trigger_s=trigger_s,
                max_wall_force_n=samples[:, -1].max(),
                wrong_buttons=wrong, released=released, standing_at_end=standing, success=success)


def record(model, output, row, wall_x=WALL_X):
    import imageio_ffmpeg
    from PIL import Image, ImageDraw, ImageFont

    width, height = 800, 450
    data, cam, view = mujoco.MjData(model), mujoco.MjvCamera(), mujoco.MjvOption()
    cam.azimuth, cam.elevation = 57, -12
    view.sitegroup[:] = 0
    view.geomgroup[3:] = 0
    name = row["trial"]
    labels = {"low": "低位", "middle": "中位", "high": "高位"}
    font = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc", 19)
    with np.load(output / f"{name}.npz") as trace:
        poses, phases = trace["qpos"], trace["press_phase"]
    with mujoco.Renderer(model, height, width) as renderer:
        writer = imageio_ffmpeg.write_frames(str(output / f"{name}.mp4"), (width, height), fps=25,
                                             codec="libx264", macro_block_size=1, output_params=["-threads", "2"])
        writer.send(None)
        try:
            for step in range(0, len(poses), 2):
                data.qpos[:] = poses[step]
                mujoco.mj_forward(model, data)
                cam.lookat[:] = [(data.qpos[0]+wall_x)/2, data.qpos[1]/2, 0.78]
                cam.distance = 2.55 + 0.95 * max(0., -data.qpos[0])
                renderer.update_scene(data, cam, scene_option=view)
                frame = Image.fromarray(renderer.render())
                draw = ImageDraw.Draw(frame)
                draw.rectangle((0, 0, width, 34), fill="#19212a")
                phase = "调用按键动作" if step and phases[step-1] else "行走与停步"
                displacement = data.qpos[model.joint(row["target"]).qposadr.item()] * 1000
                hit = row["trigger_s"] is not None and step * DT >= row["trigger_s"]
                draw.text((12, 2), f"14 万步 motion   |   {labels[row['target']]}按钮   |   {phase}   |   "
                          f"{step*DT:.2f} 秒   |   实际行程 {displacement:.1f} 毫米"
                          + ("   |   已触发" if hit else ""), font=font, fill="white")
                writer.send(np.asarray(frame))
        finally:
            writer.close()


def check_alignment(c, rep, refs, decimation, report, output):
    """用首次名义走停测出的横向偏差调整一次开局位置。"""
    from training.p4_config import put_json

    nominal = next(row for row in report["trials"] if row["walk"] and row["start_y_offset_m"] == 0)
    if nominal["stop"] is None:
        return
    dy = -nominal["stop"]["xy_m"][1]
    directory = output / "alignment-check"
    directory.mkdir()
    rows = [trial(c, rep, refs, decimation, target, True, dy, directory) for target in PADS]
    put_json(directory / "results.json", dict(measured_trial=nominal["trial"], offset_m=dy, trials=rows))
    for row in rows:
        if row["success"]:
            record(c.model, directory, row)


def main():
    from training.p4_config import put_json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    c, rep, refs, decimation = setup()
    report = dict(actor=str(REPORTS / "actor-best.pt"), checkpoint_step=140000, mode="motion",
                  walk_clip=WALK, wall_x_m=WALL_X, button_face_x_m=FACE_X, buttons=PADS,
                  radius_m=RADIUS, travel_m=TRAVEL, trigger_m=TRIGGER, release_m=RELEASE,
                  control_dt_s=DT, physics_dt_s=c.model.opt.timestep, trials=[])
    for walking, offsets in ((True, (0., -0.08, 0.08)), (False, (0.,))):
        for dy in offsets:
            for target in PADS:
                row = trial(c, rep, refs, decimation, target, walking, dy, output)
                report["trials"].append(row)
                print(row["trial"], row["end"], row["stop"], row["max_target_travel_m"], row["success"], flush=True)
    put_json(output / "results.json", report)
    for row in report["trials"]:
        if row["walk"] and (row["start_y_offset_m"] == 0 or row["success"]):
            record(c.model, output, row)
    check_alignment(c, rep, refs, decimation, report, output)


if __name__ == "__main__":
    use_official_sources()
    main()
