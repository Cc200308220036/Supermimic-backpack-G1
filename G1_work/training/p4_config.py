"""Resolve the P4 inputs and reconstruct the local training configuration."""

import os
import subprocess
import sys
from dataclasses import fields, is_dataclass
from functools import partial
from importlib import metadata
from pathlib import Path

from data_tools.bones_seed import digest, put_json

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
UPSTREAM = {
    "supermimic-main": "5fb92297ab4fe3d86629d9f0c635334791bb0d5f",
    "mjlab_research": "379c55e88b1dec73f93943e524a879b2ebbf45c5",
}
REVISION = "2f59b2077b9da34dd4e43618e705c7cb962c9a66"


def configure_process(output, *, warp_cache=None, compiler_cache=None):
    cache = compiler_cache or output
    for key in ("DISPLAY", "WAYLAND_DISPLAY", "WANDB_API_KEY"):
        os.environ.pop(key, None)
    os.environ.update(
        WANDB_MODE="offline",
        WANDB_DIR=str(output),
        WANDB_CACHE_DIR=str(output / "wandb-cache"),
        WANDB_CONFIG_DIR=str(output / "wandb-config"),
        WANDB_DATA_DIR=str(output / "wandb-data"),
        MUJOCO_GL="egl",
        TORCHINDUCTOR_CACHE_DIR=str(cache / "inductor-cache"),
        TRITON_CACHE_DIR=str(cache / "triton-cache"),
    )
    import warp

    warp.config.kernel_cache_dir = str(warp_cache or output / "warp-cache")


def versions():
    import mjlab
    import supermimic

    for repo, module in zip(UPSTREAM, (supermimic, mjlab), strict=True):
        path = ROOT.parent / repo
        if not Path(module.__file__).resolve().is_relative_to(path):
            raise ValueError(f"Unexpected {module.__name__} import: {module.__file__}")
        if subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"], text=True).strip() != UPSTREAM[repo]:
            raise ValueError(f"Unexpected checked-out revision: {path}")
        if subprocess.check_output(["git", "-C", path, "status", "--porcelain"], text=True):
            raise ValueError(f"Upstream work tree contains changes: {path}")
    return runtime_versions() | {"upstream": UPSTREAM}


def runtime_versions():
    import torch

    return {
        "python": sys.version, "executable": sys.executable,
        "packages": {
            name: metadata.version(name)
            for name in ("torch", "mujoco-core", "warp-lang", "mujoco-warp", "wandb")
        },
        "device_name": torch.cuda.get_device_name(),
        "cuda_build": torch.version.cuda,
    }


def resolve_inputs(config, count=None, *, split="train"):
    import json
    import numpy as np

    manifest_path = ROOT / config["data_manifest"]
    training_path = ROOT / config["training_list"]
    robot_path = (ROOT / config["robot_xml"]).resolve(strict=True)
    control_path = ROOT / config["control_manifest"]
    manifest = json.loads(manifest_path.read_text())
    control = json.loads(control_path.read_text())
    if split not in {"train", "validation"}:
        raise ValueError(f"Unknown motion split: {split}")
    expanded = "validation_list" in config
    if expanded and manifest.get("dataset_version") is None:
        raise ValueError("An explicit validation list requires a versioned motion manifest")
    splits = {name: manifest[name] for name in ("train", "validation")}
    paths = {name: [str(Path(manifest["npz_root"]) / clip) for clip in clips]
             for name, clips in splits.items()}
    if (
        training_path.read_text().splitlines() != paths["train"]
        or not all(items and len(items) == len(set(items)) for items in paths.values())
        or (not expanded and [len(items) for items in paths.values()] != [37, 11])
        or set(splits["train"]) & set(splits["validation"])
        or manifest["revision"] != REVISION
        or manifest["target_fps"] != 50
        or digest(robot_path) != manifest["robot_xml_sha256"]
    ):
        raise ValueError("Unexpected data lists, revision, rate or robot")
    validation_path = ROOT / config.get("validation_list", "configs/data/bones_seed_validation.txt")
    if split == "validation":
        training_path = validation_path
    if (expanded or split == "validation") and validation_path.read_text().splitlines() != paths["validation"]:
        raise ValueError("Unexpected validation list")
    indices = {row["npz"]: row for row in manifest["clips"] if row.get("npz")}
    names = [row["joint_name"] for row in control["joints"]]
    if expanded:
        groups = {name: {indices[clip]["source_group"] for clip in items} for name, items in splits.items()}
        identities = [indices[clip]["clip_id"] for items in splits.values() for clip in items]
        if groups["train"] & groups["validation"] or len(identities) != len(set(identities)):
            raise ValueError("Overlapping motion identities or performers")
        if manifest["joint_names"] != names:
            raise ValueError("Manifest joint order differs from the robot")
    if count is not None and not 0 < count <= len(paths[split]):
        raise ValueError(f"Invalid clip count for {split}: {count}")
    clips, end = [], 0
    for relative, local in zip(splits[split][:count], paths[split][:count], strict=True):
        row = indices[relative]
        path = (ROOT / local).resolve(strict=True)
        identity = digest(path)
        with np.load(path, allow_pickle=False) as data:
            fps, frames = data["fps"].item(), len(data["joint_pos"])
            if (
                identity != row["npz_sha256"] or fps != 50 or frames != row["frames"]
                or data["joint_names"].tolist() != names
            ):
                raise ValueError(f"Unexpected motion file contents: {path}")
        clips.append({
            "clip_id": row["clip_id"], "path": str(path), "sha256": identity,
            "frames": frames, "fps": fps, "start": end, "end": end + frames,
        })
        end += frames
    files = {
        str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p): digest(p)
        for p in (manifest_path, training_path, control_path, robot_path)
    }
    return {"revision": REVISION, "clips": clips, "joint_names": names, "files": files}


def make_env_cfg(config, clips, *, episode_length_s=None, recorder=None):
    from mjlab.managers.recorder_manager import RecorderTermCfg
    from mjlab.tasks.registry import list_tasks, load_env_cfg

    from training.backpack_task import TASK_ID, register_backpack_task

    if TASK_ID not in list_tasks():
        register_backpack_task(ROOT / config["robot_xml"])
    cfg = load_env_cfg(TASK_ID)
    cfg.seed = config["seed"]
    if "mujoco_solver" in config:
        cfg.sim.mujoco.iterations = config["mujoco_solver"]["iterations"]
        cfg.sim.mujoco.ls_iterations = config["mujoco_solver"]["ls_iterations"]
    motion = cfg.commands["motion"]
    paths = [clip["path"] for clip in clips]
    motion.motion_file = paths[0] if len(paths) == 1 else paths
    sampling_mode = config.get("motion_sampling_mode", "start")
    motion.sampling_mode = "external" if sampling_mode == "return" else sampling_mode
    if config.get("paper_training"):
        from training.paper_training import PaperMotionCommandCfg

        motion = PaperMotionCommandCfg(**{field.name: getattr(motion, field.name) for field in fields(motion)})
        cfg.commands["motion"] = motion
    motion.pose_range = dict.fromkeys(("x", "y", "z", "roll", "pitch", "yaw"), (0.0, 0.0))
    motion.velocity_range = motion.pose_range.copy()
    motion.joint_position_range = (0.0, 0.0)
    if episode_length_s is not None:
        cfg.episode_length_s = episode_length_s
    elif "episode_length_s" in config:
        cfg.episode_length_s = config["episode_length_s"]
        if cfg.episode_length_s <= max(clip["frames"] / clip["fps"] for clip in clips):
            raise ValueError("Training time limit must exceed the longest reference")
    if recorder is not None:
        cfg.recorders["p4_terminal"] = RecorderTermCfg(func=recorder)
    if "walk_stop" in config:
        from training.velocity_command import configure_velocity_env
        configure_velocity_env(cfg, motion, config["walk_stop"]["standing_reference"])
    return cfg


def make_runner_cfg(config, profile, run_name):
    from supermimic.learners.policy_learner import ActorCriticPolicyLearnerCfg
    from supermimic.learners.wm_learner import WorldModelLearnerCfg
    from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg
    from supermimic.tasks.task_spec import TasksCfg, VelocityTaskCfg

    budget = config["profiles"][profile]
    return SuperMimicRunnerCfg(
        run_name=run_name,
        wandb_run_path=None,
        representation="gencoord",
        actor_obs="proprio",
        history_length=10,
        sampling_mode=config.get("motion_sampling_mode", "start"),
        slot_mix=config.get("slot_mix", {"motion": 1.0, "velocity": 0.0}),
        tasks=TasksCfg(velocity=VelocityTaskCfg(**config.get("velocity_task", {}))),
        buffer_size=budget["buffer_size"],
        wm=WorldModelLearnerCfg(
            num_batches=budget.get("wm_num_batches", 1), batch_size=budget["wm_batch_size"], horizon=8,
        ),
        policy=ActorCriticPolicyLearnerCfg(
            num_batches=1, batch_size=budget["policy_batch_size"],
            horizon=budget["policy_horizon"],
            **budget.get("policy_options", {}),
        ),
        replay_ratio=budget["replay_ratio"],
        log_interval=budget.get("log_interval", 8),
        max_iterations=budget["max_iterations"],
        save_interval=budget["save_interval"],
        **{k: tuple(v) if isinstance(v, list) else v for k, v in config["network"].items()},
    )


def describe(value):
    """Serialize resolved configuration with stable names for Python callables."""
    import math
    from enum import Enum

    if isinstance(value, Enum):
        return describe(value.value)
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, partial):
        return {
            "callable": describe(value.func), "args": describe(value.args),
            "kwargs": describe(value.keywords),
        }
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: describe(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, dict):
        return {str(key): describe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [describe(item) for item in value]
    if hasattr(value, "__qualname__"):
        return f"{value.__module__}.{value.__qualname__}"
    return str(value)


def model_layout(runner):
    env = runner.env.unwrapped
    rep, context = runner._representation, runner._sim_context
    obs = runner.env.get_observations()
    joint_action = env.action_manager.get_term("joint_pos")
    from supermimic.representations import GOAL_FRAME_STRIDE, NUM_GOAL_FRAMES, PROPRIO_NOISE_HALF_WIDTHS

    return {
        "physics_dt_s": env.physics_dt, "policy_dt_s": env.step_dt,
        "decimation": env.cfg.decimation, "gravity_m_s2": env.sim.mj_model.opt.gravity.tolist(),
        "full_state_dim": obs["full_state"].shape[-1], "sensor_dim": obs["actor"].shape[-1],
        "env_goal_dim": obs["goal"].shape[-1], "actor_goal_dim": runner._active_task_specs[0].goal_dim,
        "history_length": runner.cfg.history_length,
        "goal_reference_frames": NUM_GOAL_FRAMES, "goal_reference_stride": GOAL_FRAME_STRIDE,
        "actor_corruption": env.cfg.observations["actor"].enable_corruption,
        "proprio_noise_half_widths": dict(PROPRIO_NOISE_HALF_WIDTHS),
        "proprio_widths": rep.proprio_term_widths(runner.env.num_actions),
        "joint_names": list(joint_action.target_names),
        "action_scale": joint_action.scale[0].tolist(), "action_offset": joint_action.offset[0].tolist(),
        "action_clip": joint_action.cfg.clip,
        "anchor": runner.motion_cmd.cfg.anchor_body_name,
        "tracked_bodies": list(runner.motion_cmd.cfg.body_names),
        "sim_context": [
            {"name": spec.name, "columns": [columns.start, columns.stop],
             "mean": context.mean[columns].tolist(), "scale": context.scale[columns].tolist()}
            for spec in context.specs for columns in [context.find(spec.name)]
        ],
    }
