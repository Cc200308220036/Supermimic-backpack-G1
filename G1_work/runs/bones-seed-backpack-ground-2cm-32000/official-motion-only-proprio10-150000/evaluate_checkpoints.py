"""在相同的参考动作和视觉按键场景中比较纯动作训练的各轮权重。"""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

from deploy.play_official_comparison import REPORTS, RUN, use_official_sources


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def list_models(run):
    comparison = read(REPORTS / "comparison.json")
    best = comparison["best_overall"]
    old = REPORTS / "actor-best.pt"
    if (best["step"], best["completed_rounds"]) != (140000, 140001):
        raise ValueError("旧按键权重的选点记录有变化")
    models = [("old-140000", old, {"actor_obs": "rep_state", "history_length": 1})]
    navigation = (
        RUN / "official-velocity-from-080000-proprio10/navigation-mixed-50000"
        / "logs/SuperMimic-GenCoord-G1/2026-12-03_00-44-21/checkpoints/step-050000"
    )
    models.append(("navigation-205000", navigation / "actor.pt", read(navigation / "metadata.json")["runner"]))

    points = run / "checkpoints"
    retained = {}
    for folder in sorted(points.glob("round-*")):
        metadata = read(folder / "metadata.json")
        weights = folder / "actor.pt"
        original = points / f"iter-{metadata['step']:06d}" / "actor.pt"
        if not weights.samefile(original):
            raise ValueError(f"权重与原始保存目录不一致 {folder}")
        retained[metadata["completed_rounds"]] = (weights, metadata["runner"])
    for folder in sorted(points.glob("iter-*")):
        completed = int(folder.name.removeprefix("iter-")) + 1
        if completed in retained:
            weights, cfg = retained[completed]
        else:
            # 同一训练进程的配置，全部常规保存点共用。
            weights, cfg = folder / "actor.pt", retained[150000][1]
        models.append((f"round-{completed:06d}", weights, cfg))
    if len(models) == 2 or models[-1][0] != "round-150000":
        raise ValueError("请使用已完成 15 万轮的正式训练目录")
    return models


def prioritized(models):
    first = {"old-140000": 0, "navigation-205000": 1, "round-140000": 2,
             "round-140001": 3, "round-150000": 4}
    return sorted(models, key=lambda row: (first.get(row[0], len(first)), row[0]))


def model_cfg(raw):
    from supermimic.runners.run_config import load_runner_cfg
    from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg

    if raw["actor_obs"] == "rep_state":
        return SuperMimicRunnerCfg(actor_obs="rep_state", history_length=1)
    return load_runner_cfg({"runner_cfg": raw})


def button_tests(models, output, *, offsets=False):
    import mujoco
    import torch
    from evaluation import click_wall_button as click
    from evaluation import visual_wall_buttons as visual
    from evaluation.reference_walk import WalkingLibrary
    from supermimic.runners.supermimic_runner import build_actor

    c, rep, refs, decimation = visual.wall.setup(click.click_scene)
    old = c.session
    library = WalkingLibrary(c, RUN / "data/motions.jsonl")
    dimensions = SimpleNamespace(representation=rep, num_actions=len(c.qpos),
                                 num_goals=c.config["control"]["observation_widths"]["goal"])
    heights = (("low", 0.43), ("middle", 0.85), ("high", 1.30))
    if offsets:
        cases = [(f"{name}-{side}", height, 1.39, y) for name, height in heights
                 for side, y in (("left", -0.15), ("right", 0.15))]
        path = output / "buttons-offsets.json"
    else:
        cases = [(name, height, 1.39, 0.0) for name, height in heights]
        cases += [("near", 0.85, 0.80, 0.0), ("far", 0.85, 4.00, 0.0)]
        path = output / "buttons.json"
    report = read(path) if path.exists() else {}
    actors = {}
    with mujoco.Renderer(c.model, visual.HEIGHT, visual.WIDTH) as renderer:
        for name, weights, raw in prioritized(models):
            if name in report:
                continue
            if name == "old-140000":
                c.session = old
            else:
                key = "navigation" if name.startswith("navigation") else "proprio"
                if key not in actors:
                    actors[key] = build_actor(model_cfg(raw), dimensions, "cpu").eval()
                    actors[key].set_slot_mix({"motion": 1.0, "velocity": 0.0})
                c.session = actors[key]
                c.session.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"), strict=True)
            rows = []
            for case, height, distance, lateral in cases:
                c.model.body(click.BUTTON).pos[1:] = [lateral, height]
                c.model.geom(click.BUTTON + "_mount").pos[1:] = [lateral, height]
                start = (click.WALL_X - distance, click.START[1])
                camera = visual.ButtonCamera(renderer, c.model)
                steps = visual.episode_steps(
                    c, rep, refs, decimation, library, camera, case, start, click.BUTTON,
                    buttons=(click.BUTTON,), align_first=True,
                )
                try:
                    while True:
                        next(steps)
                except StopIteration as done:
                    rows.append(dict(done.value, case=case, height_m=height,
                                     start_distance_m=distance, lateral_m=lateral))
            report[name] = {"actor": str(weights), "cases": rows}
            write(path, report)
            print(name, sum(row["success"] for row in rows), flush=True)


def tracking_tests(models, output):
    import torch
    from evaluation.fs3_rollout import paper_startup_conditions, set_startup_conditions
    from supermimic.runners.supermimic_runner import build_actor, build_world_model
    from supermimic.scripts.train_utils import create_env, setup_device
    from training.p4_config import make_env_cfg
    from training.p4_runner import PhysicalRecorder

    protocol = read(REPORTS / "conditions.json")
    clips = read(Path(protocol["clips"]))
    if Counter(clip["task"] for clip in clips) != protocol["clip_counts"]:
        raise ValueError("参考动作数量与原评测不一致")
    dt = protocol["control_step_s"]
    limits = [clip["ordinary_limit_control_steps"] for clip in clips]
    env_cfg = make_env_cfg(
        {"robot_xml": "../g1_backpack_mjlab/xmls/g1.xml", "seed": 42,
         "mujoco_solver": protocol["mujoco_solver"], "motion_sampling_mode": "start"},
        clips, episode_length_s=math.nextafter(max(limits) * dt, 0.0), recorder=PhysicalRecorder,
    )
    device = setup_device("cuda:0")
    base = create_env(env_cfg, len(clips), device)
    path = output / "tracking.json"
    report = read(path) if path.exists() else {}
    try:
        set_startup_conditions(base.unwrapped, paper_startup_conditions(base.unwrapped))
        wm = build_world_model(model_cfg(models[0][2]), base, device)
        actors = {}
        for name, weights, raw in prioritized(models):
            if name in report:
                continue
            key = (raw["actor_obs"], bool(raw.get("velocity_history_encoder")))
            if key not in actors:
                actors[key] = build_actor(model_cfg(raw), wm, device).eval()
                actors[key].set_slot_mix({"motion": 1.0, "velocity": 0.0})
            actor = actors[key]
            actor.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"), strict=True)
            result = track(base, wm.representation, actor, clips, limits, protocol)
            report[name] = {"actor": str(weights), **result}
            write(path, report)
            print(name, result["completed"], f'{result["return"]:.5f}', flush=True)
    finally:
        base.close()


def track(base, rep, actor, clips, limits, protocol):
    import torch
    from supermimic.tasks.task_spec import build_actor_obs_td

    with torch.inference_mode():
        env = base.unwrapped
        command = env.command_manager.get_term("motion")
        recorder = env.recorder_manager.get_term("p4_terminal")
        ids = torch.arange(len(clips), device=base.device)
        starts = torch.tensor([clip["start"] for clip in clips], device=base.device)
        lengths = torch.tensor([clip["frames"] for clip in clips], device=base.device)
        assert torch.equal(starts + lengths, command.motion.motion_ends)
        base.reset()
        command.set_time_steps(ids, starts)
        command._write_reference_state_to_sim(
            ids, command.body_pos_w[:, 0], command.body_quat_w[:, 0],
            command.body_lin_vel_w[:, 0], command.body_ang_vel_w[:, 0],
            command.joint_pos, command.joint_vel,
        )
        env.scene.write_data_to_sim()
        env.sim.forward()
        command.update_relative_body_poses()
        env.sim.sense()
        env.observation_manager.compute(update_history=True, env_ids=ids)
        env.episode_length_buf.copy_(env.max_episode_length - torch.tensor(limits, device=base.device))
        obs = base.get_observations()
        active = torch.ones_like(ids, dtype=torch.bool)
        steps = torch.zeros_like(ids)
        returns = torch.zeros_like(ids, dtype=torch.float64)
        pelvis = torch.zeros_like(returns)
        joint_error = torch.zeros_like(returns)
        terms = env.termination_manager.active_terms
        flags = torch.zeros(len(terms), len(clips), device=base.device, dtype=torch.bool)
        history = None
        for _ in range(max(limits)):
            before = command.time_steps.clone()
            full = obs["full_state"]
            proprio = actor.obs_dim != rep.rep_state_dim
            sensor = obs["actor"] if proprio else rep.represent(full)
            if history is None:
                history = sensor[:, None].repeat(1, actor.history_length, 1)
            else:
                history = torch.cat((history[:, 1:], sensor[:, None]), dim=1)
            _, goal = rep.compute_wm_goal(command.motion, before, rep.extract_aux_state(full))
            action = actor(build_actor_obs_td({"motion": goal}, history))
            recorder.terminal = None
            obs, reward, done, _ = base.step(action)
            current = obs["full_state"][:, :36].clone()
            if recorder.terminal is not None:
                current[done.bool()] = recorder.terminal["qpos"]
            steps += active
            returns += torch.where(active, reward, 0)
            # Each post-action state is compared with the corresponding next
            # reference, clipped to the last frame of its motion.
            ref = (before + 1).minimum(starts + lengths - 1).maximum(starts)
            motion = command.motion
            xy_error = (current[:, :2] - motion.root_pos_w[ref, :2]).norm(dim=-1)
            q_error = (current[:, 7:36] - motion.joint_pos[ref]).abs().mean(dim=-1)
            pelvis += torch.where(active, xy_error, 0)
            joint_error += torch.where(active, q_error, 0)
            ended = active & done.bool()
            for i, term in enumerate(terms):
                flags[i] |= ended & env.termination_manager.get_term(term)
            active &= ~done.bool()
        assert not active.any()
        ceiling = protocol["maximum_reward_per_step"]
        cases = []
        for clip, n, reward, xy, error, end in zip(
            clips, steps.tolist(), (returns / (ceiling * lengths)).tolist(),
            (pelvis / steps).tolist(), (joint_error / steps).tolist(), flags.T.tolist(), strict=True
        ):
            final = dict(zip(terms, end, strict=True))
            complete = final["motion_end"] and sum(end) == 1
            assert not complete or n == clip["frames"]
            cases.append(dict(clip_id=clip["clip_id"], task=clip["task"], scenario=clip["scenario"],
                              steps=n, frames=clip["frames"], complete=complete, termination=final,
                              returns=reward, pelvis_xy_mae_m=xy, joint_mae_rad=error))
        groups = {}
        for task in protocol["clip_counts"]:
            rows = [row for row in cases if row["task"] == task]
            groups[task] = {"completed": sum(row["complete"] for row in rows), "total": len(rows),
                            "return": mean(row["returns"] for row in rows),
                            "pelvis_xy_mae_m": mean(row["pelvis_xy_mae_m"] for row in rows),
                            "joint_mae_rad": mean(row["joint_mae_rad"] for row in rows)}
        return {"completed": sum(row["complete"] for row in cases),
                "return": mean(group["return"] for group in groups.values()),
                "groups": groups, "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("mode", choices=("tracking", "buttons", "button-offsets"))
    parser.add_argument("--model", action="append", help="只测指定名称，可重复")
    args = parser.parse_args()
    use_official_sources()
    import torch
    torch.set_num_threads(1)
    args.output.mkdir(exist_ok=True, parents=True)
    models = list_models(args.run)
    if args.model:
        selected = set(args.model)
        if selected - {row[0] for row in models}:
            parser.error("指定的权重名称不存在")
        models = [row for row in models if row[0] in selected]
    if args.mode == "tracking":
        tracking_tests(models, args.output)
    else:
        button_tests(models, args.output, offsets=args.mode == "button-offsets")


if __name__ == "__main__":
    main()
