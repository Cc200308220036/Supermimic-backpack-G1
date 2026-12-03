"""在原生 MuJoCo 中对比动作、混合、速度接续和蒸馏权重。"""

import argparse
from contextlib import ExitStack
from dataclasses import replace
import json
import math
import os
from pathlib import Path
from queue import Empty, SimpleQueue
import sys
from time import monotonic

import mujoco
import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/bones-seed-backpack-ground-2cm-32000"
REPORTS = RUN / "official-48-motion-comparison"
STANDING_POSE = RUN / "evaluation/static-hold/reference.npz"
VELOCITY_RANKING = RUN / "official-velocity-from-140000/evaluation/checkpoint-comparison/ranking.json"
DISTILLATION_CHECKPOINTS = (
    RUN / "official-velocity-distillation/logs/SuperMimic-GenCoord-G1"
    / "2026-12-01_12-00-18/checkpoints"
)
CONTINUATION_STEPS = (55_000, 100_000)
CONTINUOUS_REFERENCE = (
    "Continuous reference | 80000 + 65000",
    RUN / "official-velocity-from-080000-proprio10/logs/SuperMimic-GenCoord-G1"
    / "2026-12-01_23-16-21/checkpoints/step-065000",
)
TEN_FRAME_WEIGHTS = (
    *((f"Distillation | step {step}", DISTILLATION_CHECKPOINTS / f"step-{step:06d}")
      for step in (20_000, 30_000)),
    CONTINUOUS_REFERENCE,
    ("Distillation | step 80000", DISTILLATION_CHECKPOINTS / "step-080000"),
)
GROUPS = ("official-motion-only-150000", "official-motion-velocity-100000")
LABELS = (
    "Motion only | step 140000",
    "Mixed | step 95000",
    *(f"Continuation | step +{step}" for step in CONTINUATION_STEPS),
    *(label for label, _ in TEN_FRAME_WEIGHTS),
)
HEADING_VELOCITY_GROUPS = range(len(GROUPS), len(LABELS))
VELOCITY_GROUPS = (1, *HEADING_VELOCITY_GROUPS)
FIRST_CLIPS = (
    "074812.npz", "074824.npz", "jog_arc_cw_loop_001__A045.npz", "028919.npz", "127040.npz",
)
SPEED_KEYS = dict(zip(map(ord, "01234"), (0.0, 0.15, 0.30, 0.50, 0.75), strict=True))
CONTROL_KEYS = set(SPEED_KEYS) | set(map(ord, " BNPRV"))


def use_official_sources():
    upstream = ROOT.parent / "official-upstream"
    sys.path[:0] = [str((upstream / project / "src").resolve(strict=True))
                    for project in ("supermimic", "mjlab_research")]


def continuation_actor_paths():
    ranking = json.loads(VELOCITY_RANKING.read_text())
    by_step = {row["continuation_steps"]: Path(row["actor"]) for row in ranking["results"]}
    paths = []
    for step in CONTINUATION_STEPS:
        actor = by_step[step].resolve(strict=True)
        metadata = json.loads((actor.parent / "metadata.json").read_text())
        if (
            metadata["initial_step"],
            metadata["continuation_steps"],
            metadata["velocity_coordinates"],
        ) != (140000, step, "heading_xy_world_yaw"):
            raise ValueError(f"续训保存点的轮数或速度坐标不匹配 {actor}")
        paths.append(actor)
    return paths


def speed_fall(env):
    data = env.sim.data
    torso = env.sim.mj_model.body("robot/torso_link").id
    return (data.qpos[:, 2] < 0.48) | (data.xmat[:, torso, 2, 2] < math.sqrt(0.5))


def refresh_state(env, command=None):
    env.scene.write_data_to_sim()
    env.sim.forward()
    if command is not None:
        command.update_relative_body_poses()
    env.sim.sense()
    return env.observation_manager.compute(update_history=True)


class Playback:
    def __init__(self, motion, speed, representation, actors, clips):
        from evaluation.tracking_metrics import reference_poses
        from supermimic.tasks.task_spec import build_actor_obs_td

        self.motion = motion
        self.speed = speed
        self.representation = representation
        self.actors = actors
        self.reference_poses = reference_poses
        self.build_actor_input = build_actor_obs_td
        self.command = motion.unwrapped.command_manager.get_term("motion")
        self.terminal = motion.unwrapped.recorder_manager.get_term("p4_terminal")
        self.clips = clips
        self.index = 0
        self.group = 0
        self.velocity_group = LABELS.index(CONTINUOUS_REFERENCE[0])
        self.velocity = False
        self.target = torch.zeros((1, 3), device=motion.device)
        self.ids = torch.zeros(1, dtype=torch.long, device=motion.device)
        self.dt = motion.unwrapped.step_dt
        with np.load(STANDING_POSE, allow_pickle=False) as pose:
            self.stance_root = torch.as_tensor(
                np.r_[pose["root_pos_w"][0], pose["root_quat_w"][0], np.zeros(6)],
                dtype=torch.float32, device=motion.device,
            )[None]
            self.stance_joints = torch.as_tensor(pose["joint_pos"][:1], device=motion.device)
        self.reset()

    @property
    def actor_index(self):
        return self.velocity_group if self.velocity else self.group

    @property
    def label(self):
        return LABELS[self.actor_index]

    def actual_forward_speed(self, heading, velocity):
        if self.velocity_group in HEADING_VELOCITY_GROUPS:
            heading = heading[:2]
            return float(heading @ velocity[:2] / max(np.linalg.norm(heading), 1e-8))
        return float(heading @ velocity[:3])

    @property
    def clip(self):
        return self.clips[self.index]

    def reset(self):
        self.steps = 0
        self.status = ""
        self.paused = False
        self.history = None
        if self.velocity:
            self.paused = True
            self.target.zero_()
            self.speed.reset()
            env = self.speed.unwrapped
            robot = env.scene["robot"]
            robot.write_root_state_to_sim(self.stance_root)
            robot.write_joint_state_to_sim(self.stance_joints, torch.zeros_like(self.stance_joints))
            robot.reset()
            self.observations = refresh_state(env)
            self.actors[self.actor_index].set_slot_mix({"velocity": 1.0})
            print(f"{self.label} | 独立速度控制 | 按速度键开始，空格以零速开始", flush=True)
            return

        self.motion.reset()
        env = self.motion.unwrapped
        frame = torch.full_like(self.ids, self.clip["start"])
        c = self.command
        c.set_time_steps(self.ids, frame)
        c._write_reference_state_to_sim(
            self.ids, c.body_pos_w[:, 0], c.body_quat_w[:, 0],
            c.body_lin_vel_w[:, 0], c.body_ang_vel_w[:, 0], c.joint_pos, c.joint_vel,
        )
        self.observations = refresh_state(env, c)
        env.episode_length_buf.fill_(env.max_episode_length - self.clip["ordinary_limit_control_steps"])
        self.terminal.terminal = None
        self.reference = self.reference_poses(self.clip)
        self.actors[self.group].set_slot_mix({"motion": 1.0})
        print(f"{self.label} | {self.index + 1}/{len(self.clips)} | {self.clip_name()}", flush=True)

    def clip_name(self):
        return f"{self.clip['scenario'].replace('_', ' ')} [{Path(self.clip['path']).stem}]"

    @torch.no_grad()
    def step(self):
        env = self.speed if self.velocity else self.motion
        actor = self.actors[self.actor_index]
        state = self.observations["full_state"]
        if actor.history_length == 1:
            sensor = self.representation.represent(state).unsqueeze(1)
        else:
            frame = self.observations["actor"].unsqueeze(1)
            if self.history is None:
                self.history = frame.repeat(1, actor.history_length, 1)
            else:
                self.history = torch.cat((self.history[:, 1:], frame), dim=1)
            sensor = self.history
        if self.velocity:
            goal = {"velocity": self.target}
        else:
            aux = self.representation.extract_aux_state(state)
            spec = next(spec for spec in actor.task_specs if spec.name == "motion")
            goal = {"motion": spec.extract_training_goal(self.command.motion, self.command.time_steps, aux)}
        action = actor(self.build_actor_input(goal, sensor))
        self.observations, _, done, _ = env.step(action)
        self.steps += 1
        if done.item():
            if self.velocity:
                self.status = "Fallen | R reset"
            else:
                manager = env.unwrapped.termination_manager
                terms = [name for name in manager.active_terms if manager.get_term(name).item()]
                self.status = "Clip complete" if "motion_end" in terms else f"Ended: {', '.join(terms)}"
            print(f"{self.label} | {self.status} | {self.steps * self.dt:.2f} s", flush=True)

    def state(self):
        if self.velocity:
            data = self.speed.unwrapped.sim.data
            qpos, qvel = data.qpos, data.qvel
        elif self.terminal.terminal is not None:
            qpos, qvel = (self.terminal.terminal[name] for name in ("qpos", "qvel"))
        else:
            data = self.motion.unwrapped.sim.data
            qpos, qvel = data.qpos, data.qvel
        return qpos[0].cpu().numpy(), qvel[0].cpu().numpy()

    def key(self, key):
        """处理按键，返回是否重新取景。"""
        if key == ord(" "):
            self.paused = not self.paused
        elif key == ord("V"):
            self.velocity = not self.velocity
            self.reset()
            return True
        elif key == ord("R"):
            self.reset()
        elif key == ord("B"):
            if self.velocity:
                index = VELOCITY_GROUPS.index(self.velocity_group)
                self.velocity_group = VELOCITY_GROUPS[(index + 1) % len(VELOCITY_GROUPS)]
            else:
                self.group = (self.group + 1) % len(self.actors)
            self.reset()
        elif self.velocity:
            if key in SPEED_KEYS and not self.status:
                speed = SPEED_KEYS[key]
                self.target[0, 0] = speed
                if self.steps == 0:
                    self.paused = False
                print(f"目标前进速度 {speed:.2f} m/s | {self.steps * self.dt:.2f} s", flush=True)
        elif key in (ord("N"), ord("P")):
            self.index = (self.index + (1 if key == ord("N") else -1)) % len(self.clips)
            self.reset()
            return True
        return False


def play(session):
    from deploy.play_native_overlay import live_window
    from deploy.record_native_overlay import add_reference_geometries
    from deploy.run_motion import rotation

    model = session.motion.unwrapped.sim.mj_model
    display = mujoco.MjData(model)
    ghost = mujoco.MjData(model)
    options = mujoco.MjvOption()
    options.sitegroup[:] = 0
    perturb = mujoco.MjvPerturb()
    keys = SimpleQueue()
    active_window = None

    def apply_display_options(handle):
        with handle.lock():
            handle.opt.geomgroup[:] = options.geomgroup
            handle.opt.sitegroup[:] = options.sitegroup
            handle.opt.flags[:] = options.flags

    def on_key(key):
        if key in CONTROL_KEYS:
            # The native viewer runs its shortcuts before calling this handler.
            if active_window is not None:
                apply_display_options(active_window)
            keys.put(key)

    def draw(viewer, *, frame_camera=False):
        qpos, qvel = session.state()
        heading = rotation(qpos[3:7])[:, 0]
        with viewer.lock():
            display.qpos[:] = qpos
            display.qvel[:] = qvel
            display.time = session.steps * session.dt
            mujoco.mj_forward(model, display)
            viewer.user_scn.ngeom = 0
            if session.velocity:
                viewer.cam.lookat[:2] = qpos[:2]
            else:
                ghost.qpos[:] = session.reference[min(session.steps, len(session.reference) - 1)]
                mujoco.mj_kinematics(model, ghost)
                add_reference_geometries(model, ghost, options, perturb, viewer.user_scn)
                viewer.cam.lookat[:2] = (qpos[:2] + ghost.qpos[:2]) / 2
            if frame_camera:
                viewer.cam.azimuth = float(np.degrees(np.arctan2(heading[1], heading[0]))) + 140
                viewer.cam.elevation = -7
                viewer.cam.distance = 2.8
                viewer.cam.lookat[2] = 0.76

        time_label = f"{session.steps * session.dt:.2f} s"
        status = session.status or ("Paused" if session.paused else "Running")
        if session.velocity:
            if session.paused and session.steps == 0:
                status = "Ready | Press a speed key"
            actual = session.actual_forward_speed(heading, qvel[:3])
            labels = "Weights\nMode\nTarget forward\nActual forward\nTime\nStatus"
            values = (f"{session.label}\nKeyboard velocity\n{session.target[0, 0].item():.2f} m/s"
                      f"\n{actual:+.2f} m/s\n{time_label}\n{status}")
            controls = "1/2/3/4  0.15/0.30/0.50/0.75 m/s | 0 Zero target\nB  Speed weights | V  Reference | R Reset | Space Pause"
        else:
            labels = "Weights\nMode\nClip\nTime\nStatus"
            values = (f"{session.label}\nReference tracking (blue ghost)\n"
                      f"{session.index + 1}/{len(session.clips)}  {session.clip_name()}\n{time_label}\n{status}")
            controls = "N/P  Next/Prev | B  Weights | R  Replay\nV  Keyboard velocity | Space Pause"
        viewer.set_texts([
            (None, mujoco.mjtGridPos.mjGRID_TOPLEFT, labels, values),
            (None, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, controls, ""),
        ])
        viewer.sync()

    print("N/P 切片，B 切换当前模式的权重，V 切换动作或速度模式，R 重播或复位，空格暂停。", flush=True)
    with live_window(model, display, on_key) as viewer:
        active_window = viewer
        apply_display_options(viewer)
        draw(viewer, frame_camera=True)
        due = monotonic() + session.dt
        next_draw = monotonic() + 1 / 30
        while viewer.is_running():
            running = not session.paused and not session.status
            timeout = min(0.05, max(0.0, due - monotonic())) if running else 0.05
            try:
                key = keys.get(timeout=timeout)
            except Empty:
                if running and monotonic() >= due:
                    session.step()
                    now = monotonic()
                    due = max(due + session.dt, now - 2 * session.dt)
                    if now >= next_draw or session.status:
                        draw(viewer)
                        next_draw = now + 1 / 30
            else:
                previous_steps = session.steps
                was_paused = session.paused
                frame_camera = session.key(key)
                draw(viewer, frame_camera=frame_camera)
                next_draw = monotonic() + 1 / 30
                if frame_camera or session.steps != previous_steps or session.paused != was_paused:
                    due = monotonic() + session.dt


def open_session(cleanup):
    from evaluation.fs3_rollout import paper_startup_conditions, set_startup_conditions
    from mjlab.managers import TerminationTermCfg
    from supermimic.runners.run_config import load_runner_cfg
    from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg, build_actor, build_world_model
    from supermimic.scripts.train_utils import create_env, setup_device
    from training.p4_config import make_env_cfg
    from training.p4_runner import PhysicalRecorder

    comparison = json.loads((REPORTS / "comparison.json").read_text())
    conditions = comparison["conditions"]
    clips = json.loads(Path(conditions["clips"]).read_text())
    config = {"robot_xml": "../g1_backpack_mjlab/xmls/g1.xml", "seed": 42,
              "mujoco_solver": conditions["mujoco_solver"], "motion_sampling_mode": "start"}
    max_steps = max(clip["ordinary_limit_control_steps"] for clip in clips)
    duration = math.nextafter(max_steps * conditions["control_step_s"], 0.0)
    motion_cfg = make_env_cfg(config, clips, episode_length_s=duration, recorder=PhysicalRecorder)
    speed_cfg = make_env_cfg(config, clips[:1])
    speed_cfg.commands.clear()
    speed_cfg.rewards.clear()
    speed_cfg.observations = {name: speed_cfg.observations[name] for name in ("full_state", "actor")}
    speed_cfg.terminations = {"fall": TerminationTermCfg(func=speed_fall)}
    speed_cfg.auto_reset = False

    device = setup_device("cuda:0")
    motion = create_env(motion_cfg, 1, device)
    cleanup.callback(motion.close)
    speed = create_env(speed_cfg, 1, device)
    cleanup.callback(speed.close)
    for wrapped in (motion, speed):
        env = wrapped.unwrapped
        set_startup_conditions(env, paper_startup_conditions(env))

    cfg = SuperMimicRunnerCfg(actor_obs=conditions["actor_obs"],
                              history_length=conditions["observation_history_frames"])
    wm = build_world_model(cfg, motion, device)
    paths = (
        REPORTS / "actor-best.pt",
        Path(comparison["best_per_group"][GROUPS[1]]["actor"]),
        *continuation_actor_paths(),
        *(point / "actor.pt" for _, point in TEN_FRAME_WEIGHTS),
    )
    mixes = [conditions["training_slot_mix"][group] for group in GROUPS]
    mixes.extend({"motion": 0.5, "velocity": 0.5} for _ in CONTINUATION_STEPS)
    configs = [replace(cfg, slot_mix=mix) for mix in mixes]
    for _, point in TEN_FRAME_WEIGHTS:
        metadata = json.loads((point / "metadata.json").read_text())
        configs.append(load_runner_cfg({"runner_cfg": metadata["runner"]}))
    actors = []
    for path, selected in zip(paths, configs, strict=True):
        actor = build_actor(selected, wm, device)
        actor.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        actors.append(actor.eval())

    priority = {name: i for i, name in enumerate(FIRST_CLIPS)}
    playlist = sorted(clips, key=lambda clip: priority.get(Path(clip["path"]).name, len(priority)))
    return Playback(motion, speed, wm.representation, actors, playlist)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        parser.error("请在带图形会话的桌面终端运行")
    use_official_sources()
    with ExitStack() as cleanup:
        play(open_session(cleanup))


if __name__ == "__main__":
    main()
