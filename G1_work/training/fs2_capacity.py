"""Load ordered FS2 motion packs through the local backpack training entry point."""

import argparse
import json
import math
import os
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from training.p4_config import (
    ROOT, configure_process, make_env_cfg, make_runner_cfg, model_layout, put_json,
    runtime_versions,
)

P5 = ROOT / "runs/p5-multi-refine-20261125/checkpoints/iter-002048"
RUN_ROOT = ROOT / "runs"


def read_checkpoint_metadata(checkpoint):
    files = json.loads((checkpoint / "files.json").read_text())
    expected = {"actor.pt", "critic.pt", "world_model.pt", "fixed_io.pt", "configuration.json"}
    if set(files) != expected:
        raise ValueError(f"Unexpected checkpoint file list: {checkpoint}")
    for name in expected:
        if (checkpoint / name).stat().st_size != files[name]["bytes"]:
            raise ValueError(f"Unexpected file size: {checkpoint / name}")
    return json.loads((checkpoint / "configuration.json").read_text())


def checked_runtime(checkpoint_meta):
    import mjlab
    import supermimic

    for name, module in (("mjlab_research", mjlab), ("supermimic-main", supermimic)):
        if not Path(module.__file__).resolve().is_relative_to(ROOT.parent / name):
            raise ValueError(f"Unexpected source path: {module.__file__}")
    local = runtime_versions()
    recorded = checkpoint_meta["versions"]
    if any(local[name] != recorded[name] for name in local):
        raise ValueError(f"Checkpoint runtime differs: {local}")
    return recorded


def reload_checkpoint(checkpoint, output, *, directed_pack=None):
    import torch
    from supermimic.runners.supermimic_runner import SuperMimicRunner
    from supermimic.scripts.train_utils import create_env, setup_device
    from training.backpack_task import TASK_ID
    from training.check_checkpoint import restore_weights
    from training.p4_runner import PhysicalRecorder, optimizer_steps

    meta = read_checkpoint_metadata(checkpoint)
    checked_runtime(meta)
    cfg = meta["config"]
    inputs = meta["inputs"]
    device = setup_device(cfg["device"])
    runner_cfg = make_runner_cfg(cfg, meta["profile"], meta["runner"]["run_name"])
    env_cfg = make_env_cfg(cfg, inputs["clips"], recorder=PhysicalRecorder)
    if "packed_motion" in inputs:
        env_cfg.commands["motion"].motion_file = inputs["packed_motion"]
    start = perf_counter()
    walk_stop = "walk_stop" in cfg
    env = create_env(env_cfg, 4 if walk_stop else 2, device)
    try:
        from training.velocity_training import WalkStopRunner
        runner_type = WalkStopRunner if walk_stop else SuperMimicRunner
        runner = runner_type(env, runner_cfg, TASK_ID, registry_name=None, device=device)
        assert model_layout(runner) == meta["layout"]
        assert runner.motion.motion_ends.dtype == torch.int64
        assert runner.motion.motion_ends.tolist() == [clip["end"] for clip in inputs["clips"]]
        assert runner.motion.fps == 50
        if "packed_motion" in inputs:
            assert runner.motion.motion_names == [clip["clip_id"] for clip in inputs["clips"]]
        checks = restore_weights(runner, checkpoint, config=cfg)
        learner = runner.policy_learner
        fresh = {
            "wm": optimizer_steps(runner.world_model_learner.optimizers[0]),
            "actor": optimizer_steps(learner.actor_optimizers[0]),
            "critic": optimizer_steps(learner.critic_optimizers[0]),
        }
        assert set(fresh.values()) == {0} and runner.replay_buffer.num_transitions == 0
        put_json(output / "reload.json", {
            "checkpoint": str(checkpoint), "saved_pid": meta["process_id"],
            "process_id": os.getpid(), "iteration": meta["iteration"], "fixed_outputs": checks,
            "saved_optimizer_steps": meta["optimizer_steps"], "new_optimizer_steps": fresh,
            "new_replay_transitions": runner.replay_buffer.num_transitions,
            **({"external_boundaries": runner.check_reload_boundaries()} if walk_stop else {}),
            "mode": "weights_and_normalization", "clips": len(inputs["clips"]),
            "frames": runner.motion.time_step_total, "elapsed_s": perf_counter() - start,
        })
        if directed_pack is not None:
            from training.fs2_boundaries import verify_boundaries, verify_device_arrays

            verify_device_arrays(runner.motion, Path(inputs["packed_motion"]), output)
            verify_boundaries(cfg, runner_cfg, checkpoint, directed_pack, output)
    finally:
        env.close()


def run_capacity(
    output, dataset, checkpoint, live_video_path=None, *, paper=False, check=False,
    max_iterations=None, velocity_fraction=None, walk_stop=False, velocity_encoder_lr=5e-5, velocity_check=False, gait_action_weight=0.0,
    retain_actor_rounds=(),
):
    import torch
    from mjlab.tasks.tracking.mdp.commands import MotionLoader
    from training.p4_runner import LocalRunner, optimizer_steps
    from training.train_backpack import train
    from data_tools.fs2_motions import load_prepared
    from training.fs3_collection import ClipSchedule, PhysicalBatches
    from training.fs3_frames import FrameSchedule

    class CapacityRunner(LocalRunner):
        def save_checkpoint(self, output, metadata, updates, counts, initial_relation=False):
            with self.checkpoint_stage(output, metadata, updates, counts, initial_relation) as stage:
                put_json(stage / "files.json", {p.name: {"bytes": p.stat().st_size} for p in sorted(stage.iterdir())})

        def configure_collection(self, output, metadata):
            self.batches, self.schedule, self.video = None, None, None
            self.replay_counts = None
            settings = metadata["config"].get("fs3_collection")
            if settings is None:
                return
            terms = self.env.unwrapped.termination_manager.active_terms
            self.batches = PhysicalBatches(output, settings["batch_iterations"], terms)
            if "frame_schedule" in settings:
                self.schedule = FrameSchedule(self, output, settings["frame_schedule"])
                if self.schedule.button_slots:
                    learner = self.policy_learner
                    initial_counts = {
                        "world_model": optimizer_steps(self.world_model_learner.optimizers[0]),
                        "actor": optimizer_steps(learner.actor_optimizers[0]),
                        "critic": optimizer_steps(learner.critic_optimizers[0]),
                    }
                    assert set(initial_counts.values()) == {0} and self.replay_buffer.num_transitions == 0
                    put_json(output / "initial-state.json", {
                        "checkpoint": str(checkpoint), "optimizer_steps": initial_counts,
                        "replay_transitions": self.replay_buffer.num_transitions,
                        "fixed_outputs": metadata["initial_fixed_outputs"],
                    })
                    self.button_mask = torch.as_tensor(self.schedule.button_mask, device=self.device)
                    self.replay_counts = {
                        name: {"button_samples": 0, "general_samples": 0}
                        for name in ("world_model", "actor")
                    }
            elif "schedule" in settings:
                self.schedule = ClipSchedule(self, output, settings["schedule"])
            if live_video_path is not None:
                from evaluation.live_video import TrainingVideo
                if not isinstance(self.schedule, FrameSchedule) or not self.schedule.button_slots:
                    raise ValueError("The training video requires an assigned button environment")
                self.video = TrainingVideo(self, live_video_path, checkpoint, metadata["config"]["seed"],
                                           metadata["inputs"]["clips"], env_id=0)

        def _step_and_store(self, actions, curr_states, actor_td, extra_fields):
            if self.video is not None:
                self.video.before_step()
            return super()._step_and_store(actions, curr_states, actor_td, extra_fields)

        def record_replay_sampling(self, world_batches, actor_starts):
            if self.replay_counts is None:
                return {}
            counts = {}
            world_starts = torch.cat([batch["motion_time"][:, 0] for batch in world_batches])
            for name, frames in (("world_model", world_starts),
                                 ("actor", actor_starts["motion_time"])):
                indices = torch.searchsorted(self.motion.motion_ends, frames.contiguous(), right=True)
                buttons = self.button_mask[indices].sum().item()
                counts[name] = {"button_samples": buttons, "general_samples": frames.numel() - buttons}
                for key, value in counts[name].items():
                    self.replay_counts[name][key] += value
            return {"replay_samples": counts}

        def check_physical_transition(self, current, curr_states, actions, obs):
            fields = (*current.values(), curr_states, actions, obs["full_state"], obs["actor"])
            if not math.isfinite(self.physical_reward_sum) or not all(torch.isfinite(field).all() for field in fields):
                raise ValueError(f"Nonfinite physical transition at iteration {self.iteration}")

        def record_transition(self, before, flags, sample):
            if self.video is not None:
                self.video.transition(sample)
            if self.batches is None:
                return super().record_transition(before, flags, sample)
            if isinstance(self.schedule, FrameSchedule):
                before = before.cpu()
                self.schedule.observe(before)
            flushed = self.batches.append(before, flags, sample)
            if flushed and self.schedule is not None:
                self.schedule.save_progress()

        def collection_complete(self):
            return self.schedule is not None and self.schedule.should_finish()

        def finish_recording(self, output):
            if getattr(self, "batches", None) is None:
                return super().finish_recording(output)
            self.batches.flush()
            if self.schedule is not None:
                self.schedule.save_progress(update_queue=False)
            if self.replay_counts is not None:
                put_json(output / "replay-sampling.json", self.replay_counts)
            if self.video is not None:
                self.video.close()

    start = perf_counter()
    config, inputs = load_prepared(dataset)
    put_json(output / "input-check.json", {"elapsed_s": perf_counter() - start,
                                          "clips": len(inputs["clips"]),
                                          "frames": inputs["clips"][-1]["end"]})
    runner_cls = CapacityRunner
    if paper:
        from training.paper_training import PaperRunner, configure_paper_run

        if velocity_fraction is not None:
            config["slot_mix"] = {"motion": 1.0 - velocity_fraction, "velocity": velocity_fraction}
            config["velocity_task"] = {"window_frames": 9, "command_noise": (0.0, 0.0, 0.0)}
        configure_paper_run(config, check, max_iterations=max_iterations)
        if retain_actor_rounds:
            budget = config["profiles"]["multi"]
            if any(not 1 <= n <= budget["max_iterations"] for n in retain_actor_rounds):
                raise ValueError("动作权重的保存轮数应在本次训练范围内")
            budget["extra_save_iterations"] = [n - 1 for n in retain_actor_rounds]
        runner_cls = PaperRunner
        if walk_stop:
            from training.velocity_training import WalkStopRunner
            stance = (dataset.parent / "evaluation/static-hold/reference.npz").resolve(strict=True)
            config["walk_stop"] = {"standing_reference": str(stance), "encoder_lr": velocity_encoder_lr,
                                   "external_fraction_of_velocity": 0.5}
            if gait_action_weight:
                config["walk_stop"]["gait_action_weight"] = gait_action_weight
            budget = config["profiles"]["multi"]
            budget["save_interval"] = 1000
            if velocity_check:
                budget.update(num_envs=32, buffer_size=1000, wm_num_batches=2, wm_batch_size=128,
                              policy_batch_size=64, replay_ratio=1)
            runner_cls = WalkStopRunner
    source_versions = (
        runtime_versions() if checkpoint is None else checked_runtime(read_checkpoint_metadata(checkpoint))
    )
    loader_init = MotionLoader.__init__

    def timed_load(motion, *args, **kwargs):
        start = perf_counter()
        loader_init(motion, *args, **kwargs)
        torch.cuda.synchronize(config["device"])
        assert motion.motion_ends.dtype == torch.int64 and motion.fps == 50
        assert motion.time_step_total == int(motion.motion_ends[-1])
        assert motion.motion_names == [clip["clip_id"] for clip in inputs["clips"]]
        put_json(output / "loader.json", {
            "elapsed_s": perf_counter() - start, "clips": len(motion.motion_names),
            "frames": motion.time_step_total, "fps": motion.fps,
            "end_dtype": str(motion.motion_ends.dtype), "device": str(motion.joint_pos.device),
            "torch_allocated_bytes": torch.cuda.memory_allocated(),
            "torch_reserved_bytes": torch.cuda.memory_reserved(),
        })

    from torch._dynamo.utils import compilation_time_metrics

    with patch.object(MotionLoader, "__init__", timed_load):
        train(config, "multi", output, initial_checkpoint=checkpoint, prepared_inputs=inputs,
              runner_cls=runner_cls, checkpoint_reader=read_checkpoint_metadata,
              source_versions=source_versions)
    put_json(output / "torch-compiler-times.json", compilation_time_metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "reload", "paper"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--initialize-from", type=Path,
                        help="Load a local checkpoint. Paper mode defaults to random weights.")
    parser.add_argument("--max-iterations", type=int, help="Total rounds, including the loaded checkpoint")
    parser.add_argument("--retain-actor-rounds", type=int, nargs="+", default=(),
                        help="已完成的训练轮数，在这些轮次另存供动作评测加载的权重")
    parser.add_argument("--velocity-fraction", type=float, help="Fraction of actor samples using velocity goals")
    parser.add_argument("--walk-stop", action="store_true", help="Train the velocity encoder with half external speed commands")
    parser.add_argument("--velocity-encoder-lr", type=float, default=5e-5)
    parser.add_argument("--gait-action-weight", type=float, default=0., help="Paired reference-action loss on physical external-command samples")
    parser.add_argument("--velocity-check", action="store_true", help="Use smaller batches and 32 physical environments")
    parser.add_argument("--check", action="store_true", help="Use the paper configuration for a 48-round check")
    parser.add_argument("--directed-pack", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--live-video-path", type=Path)
    args = parser.parse_args()
    if args.retain_actor_rounds and (args.mode != "paper" or args.walk_stop or args.velocity_fraction is not None):
        parser.error("--retain-actor-rounds 适用于纯动作论文训练")
    if args.walk_stop and (args.mode != "paper" or args.velocity_fraction != 0.5 or not args.initialize_from):
        parser.error("--walk-stop requires paper, --velocity-fraction 0.5 and --initialize-from")
    if not math.isfinite(args.gait_action_weight) or args.gait_action_weight < 0 or (args.gait_action_weight and not args.walk_stop):
        parser.error("--gait-action-weight requires a finite nonnegative weight and --walk-stop when enabled")
    if args.velocity_check and not args.walk_stop:
        parser.error("--velocity-check requires --walk-stop")
    if not math.isfinite(args.velocity_encoder_lr) or args.velocity_encoder_lr <= 0:
        parser.error("velocity encoder learning rate must be positive and finite")
    if args.check and args.mode != "paper":
        parser.error("--check requires paper mode")
    if args.check and args.initialize_from:
        parser.error("--check uses random weights")
    if args.max_iterations is not None or args.velocity_fraction is not None:
        if args.mode != "paper" or args.check:
            parser.error("--max-iterations and --velocity-fraction require a full paper run")
    if args.max_iterations is not None and args.max_iterations <= 0:
        parser.error("--max-iterations must be positive")
    if args.velocity_fraction is not None and not 0.0 < args.velocity_fraction < 1.0:
        parser.error("--velocity-fraction must be between zero and one, exclusive")
    if args.mode == "paper" and (args.directed_pack or args.live_video_path):
        parser.error("paper mode uses the entire prepared pack and does not record live video")
    if args.mode in ("run", "paper") and args.dataset is None:
        parser.error("Training requires a prepared dataset")
    output = args.output.resolve()
    if output.parent == RUN_ROOT or not output.is_relative_to(RUN_ROOT):
        parser.error("Output must be within a capacity run directory")
    checkpoint = args.initialize_from
    if checkpoint is None and args.mode != "paper":
        checkpoint = P5
    checkpoint = checkpoint.resolve(strict=True) if checkpoint is not None else None
    dataset = args.dataset.resolve(strict=True) if args.dataset else None
    directed = args.directed_pack.resolve(strict=True) if args.directed_pack else None
    cache = args.cache.resolve(strict=True) if args.cache else output
    output.mkdir(exist_ok=False, parents=True)
    os.environ["TMPDIR"] = str(output / "tmp")
    (output / "tmp").mkdir()
    configure_process(output, warp_cache=cache / "warp-cache", compiler_cache=cache)
    if args.mode in ("run", "paper"):
        video_path = args.live_video_path.resolve() if args.live_video_path else None
        os.chdir(output)
        run_capacity(
            output, dataset, checkpoint, video_path, paper=args.mode == "paper", check=args.check,
            max_iterations=args.max_iterations, velocity_fraction=args.velocity_fraction, walk_stop=args.walk_stop,
            velocity_encoder_lr=args.velocity_encoder_lr, velocity_check=args.velocity_check, gait_action_weight=args.gait_action_weight,
            retain_actor_rounds=args.retain_actor_rounds,
        )
    else:
        os.chdir(output)
        reload_checkpoint(checkpoint, output, directed_pack=directed)


if __name__ == "__main__":
    main()
