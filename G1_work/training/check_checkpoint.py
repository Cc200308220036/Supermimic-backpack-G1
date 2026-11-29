"""Strictly reload a P4 snapshot in a fresh process and run physical episodes."""

import argparse
import json
import os
from contextlib import contextmanager
from pathlib import Path

from training.p4_config import (
    RUNS, configure_process, describe, digest, make_env_cfg, make_runner_cfg,
    model_layout, put_json, resolve_inputs, versions,
)


def read_checkpoint(checkpoint):
    files = json.loads((checkpoint / "files.json").read_text())
    required = {"actor.pt", "critic.pt", "world_model.pt", "fixed_io.pt", "configuration.json"}
    if set(files) != required:
        raise ValueError(f"Unexpected checkpoint files: {set(files)}")
    for name, info in files.items():
        path = checkpoint / name
        if path.stat().st_size != info["bytes"] or digest(path) != info["sha256"]:
            raise ValueError(f"File verification failed: {path}")
    return json.loads((checkpoint / "configuration.json").read_text())



def restore_weights(runner, checkpoint, *, config=None):
    import torch
    from training.p4_runner import fixed_io

    def load(name):
        return torch.load(checkpoint / name, map_location="cpu", weights_only=True)

    wm, learner = runner._wm, runner.policy_learner
    payload = load("world_model.pt")
    assert set(payload) == {"dynamics", "sim_context"}
    wm.dynamics.load_state_dict(payload["dynamics"], strict=True)
    wm.sim_context.load_state_dict(payload["sim_context"], strict=True)
    learner.actor.load_state_dict(load("actor.pt"), strict=True)
    critic = learner.critic
    if hasattr(critic, "motion") and "walk_stop" not in (config or {}):
        critic = critic.motion
    critic.load_state_dict(load("critic.pt"), strict=True)
    payload = load("fixed_io.pt")
    precision = (config or {}).get("world_model_matmul_precision")
    if precision in {"tf32", "fp32"}:
        from functools import partial
        from training.paper_models import PaperDynamics

        matmul = torch.backends.cuda.matmul
        previous = matmul.fp32_precision
        try:
            matmul.fp32_precision = "ieee" if precision == "fp32" else "tf32"
            _, values = fixed_io(runner, payload["inputs"],
                                 predict_dynamics=partial(PaperDynamics.forward, wm.dynamics))
        finally:
            matmul.fp32_precision = previous
    else:
        _, values = fixed_io(runner, payload["inputs"])
    if values.keys() != payload["outputs"].keys():
        raise ValueError("Saved fixed inputs and outputs cover different branches")
    checks = {}
    for key, value in values.items():
        target = payload["outputs"][key]
        torch.testing.assert_close(value.cpu(), target, atol=1e-6, rtol=1e-5)
        checks[key] = {"shape": list(value.shape), "max_abs_error": (value.cpu() - target).abs().max().item()}
    return checks


@contextmanager
def loaded_checkpoint(checkpoint, output, *, eval_clips=None, seed=None, episode_length_s=None):
    from supermimic.runners.supermimic_runner import SuperMimicRunner
    from supermimic.scripts.train_utils import create_env, setup_device

    from training.backpack_task import TASK_ID
    from training.p4_runner import PhysicalRecorder

    meta = read_checkpoint(checkpoint)
    cfg, profile = meta["config"], meta["profile"]
    assert meta["versions"] == versions()
    inputs = resolve_inputs(cfg, cfg["profiles"][profile]["clips"])
    assert inputs == meta["inputs"]
    assert meta["task_id"] == TASK_ID and meta["registry_name"] is None
    runner_cfg = make_runner_cfg(cfg, profile, meta["runner"]["run_name"])
    assert describe(runner_cfg) == meta["runner"]
    device = setup_device(cfg["device"])
    env_cfg = make_env_cfg(cfg, inputs["clips"], recorder=PhysicalRecorder)
    training_envs = cfg["profiles"][profile]["num_envs"]
    env_cfg.scene.num_envs = training_envs
    env_cfg.scene.terrain.num_envs = training_envs
    assert describe(env_cfg) == meta["env"]
    if eval_clips is None:
        eval_clips = inputs["clips"]
    else:
        env_cfg = make_env_cfg(cfg, eval_clips, recorder=PhysicalRecorder, episode_length_s=episode_length_s)
        env_cfg.seed = seed
    env = create_env(env_cfg, 1, device)
    try:
        runner = SuperMimicRunner(env, runner_cfg, TASK_ID, registry_name=None, device=device)
        assert model_layout(runner) == meta["layout"]
        assert runner.motion.motion_ends.tolist() == [clip["end"] for clip in eval_clips]

        checks = restore_weights(runner, checkpoint, config=cfg)
        put_json(output / "reload.json", {
            "checkpoint": str(checkpoint), "iteration": meta["iteration"], "updates": meta["updates"],
            "optimizer_steps": meta["optimizer_steps"], "process_id": os.getpid(),
            "fixed_outputs": checks, "rtol": 1e-5, "atol": 1e-6,
        })
        yield runner, meta
    finally:
        env.close()


def verify(checkpoint, output, steps, run_physics):
    from evaluation.backpack_rollout import physical_episode

    with loaded_checkpoint(checkpoint, output) as (runner, meta):
        inputs = meta["inputs"]
        cfg = meta["config"]
        env = runner.env.unwrapped
        learner = runner.policy_learner
        if run_physics:
            learner.actor.eval()
            # Both mjlab corruption and the Runner's own proprio jitter are off here.
            runner._representation._proprio_noise_bounds.zero_()
            end = inputs["clips"][0]["end"]
            result = {
                "layout": meta["layout"], "seed": cfg["seed"], "proprio_noise_enabled": False,
                "auto_reset": env.cfg.auto_reset,
                "episodes": {
                    "actor_from_start": physical_episode(runner, steps, frame=0),
                    "ordinary_timeout": physical_episode(runner, 1, frame=0, timeout_next=True),
                    "reference_end": physical_episode(runner, 2, frame=end - 2),
                    "reference_end_and_timeout": physical_episode(runner, 1, frame=end - 1, timeout_next=True),
                },
            }
            episodes = result["episodes"]
            assert episodes["ordinary_timeout"]["time_out"] and not episodes["ordinary_timeout"]["motion_end"]
            assert episodes["reference_end"]["reached_clip_end_without_failure"]
            assert not episodes["reference_end"]["time_out"]
            assert episodes["reference_end_and_timeout"]["motion_end"] and episodes["reference_end_and_timeout"]["time_out"]
            if len(inputs["clips"]) > 1:
                # A bounded set of seeded resets makes real transitions to other clip starts observable.
                reset_frames = [episodes["reference_end"]["records"][-1]["reference_after_env_step"]]
                for _ in range(7):
                    if any(ref >= end for ref in reset_frames):
                        break
                    episode = physical_episode(runner, 1, frame=end - 1)
                    assert episode["motion_end"]
                    reset_frames.append(episode["records"][-1]["reference_after_env_step"])
                    episodes[f"reference_end_repeat_{len(reset_frames) - 1}"] = episode
                assert any(ref >= end for ref in reset_frames)
                if runner.cfg.sampling_mode == "start":
                    assert set(reset_frames) <= {row["start"] + 1 for row in inputs["clips"]}
                else:
                    assert all(any(clip["start"] < ref < clip["end"] for clip in inputs["clips"])
                               for ref in reset_frames)
                result["reference_end_reset_frames"] = reset_frames
            put_json(output / "rollout.json", result)
            print({name: row["termination_terms"] for name, row in episodes.items()})
        print(f"P4 checkpoint loaded: {checkpoint}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--weights-only", action="store_true")
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve(strict=True)
    if (not checkpoint.is_relative_to(RUNS) or checkpoint.parent.name != "checkpoints"
            or args.steps < 1):
        parser.error("expected runs/<run-id>/checkpoints/<checkpoint> and positive --steps")
    output = checkpoint.parent.parent / f"verification-{checkpoint.name}"
    output.mkdir(exist_ok=False)
    configure_process(output, warp_cache=checkpoint.parent.parent / "warp-cache")
    verify(checkpoint, output, args.steps, not args.weights_only)


if __name__ == "__main__":
    main()
