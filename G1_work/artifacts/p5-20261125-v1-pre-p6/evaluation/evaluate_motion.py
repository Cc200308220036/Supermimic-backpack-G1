"""Evaluate a local checkpoint under the fixed P5 physical protocol."""

import argparse
import csv
import json
import re
from pathlib import Path
from time import perf_counter

from training.check_checkpoint import loaded_checkpoint
from training.p4_config import ROOT, RUNS, configure_process, put_json, resolve_inputs

PROTOCOL = ROOT / "configs/eval/p5_tracking.json"


def eval_inputs(config, scope):
    manifest = json.loads((ROOT / config["data_manifest"]).read_text())
    categories = {row["clip_id"]: row["category"] for row in manifest["clips"]}
    groups = ("train", "validation") if scope == "full" else ("train",)
    candidates = [
        dict(clip, split=split, category=categories[clip["clip_id"]])
        for split in groups
        for clip in resolve_inputs(config, 1 if scope == "pilot" else None, split=split)["clips"]
    ]
    if scope not in {"pilot", "full"}:
        train = candidates
        candidates = [clip for clip in train if clip["clip_id"] == scope]
        if not candidates:
            candidates = [
                dict(clip, split="validation", category=categories[clip["clip_id"]])
                for clip in resolve_inputs(config, split="validation")["clips"] if clip["clip_id"] == scope
            ]
        if not candidates:
            raise ValueError(f"Unknown motion clip: {scope}")
    end = 0
    for clip in candidates:
        clip["start"], clip["end"] = end, end + clip["frames"]
        end = clip["end"]
    return candidates


def summarize(rows, protocol):
    groups = {}
    for split in ("train", "validation"):
        selected = [row for row in rows if row["split"] == split]
        if selected:
            groups[split] = {
                "episodes": len(selected), "complete": sum(row["complete"] for row in selected),
                "categories": {
                    category: {"episodes": sum(r["category"] == category for r in selected),
                               "complete": sum(r["category"] == category and r["complete"] for r in selected)}
                    for category in sorted({r["category"] for r in selected})
                },
            }
    pilot = next((r for r in rows if r["clip_id"] == protocol["first_walk"]), None)
    rules = protocol["acceptance"]
    pilot_pass = pilot is not None and pilot["complete"] and (
        pilot["pelvis_mean_m"] <= rules["first_walk_mean_pelvis_position_error_m"]
        and pilot["joint_mae_rad"] <= rules["first_walk_mean_joint_absolute_error_rad"]
    )
    full_pass = (groups.get("train", {}).get("episodes") == 37
                 and groups.get("validation", {}).get("episodes") == 11
                 and groups["train"]["complete"] >= rules["train_complete_min"]
                 and groups["validation"]["complete"] >= rules["validation_complete_min"])
    return {"splits": groups, "pilot": pilot, "pilot_pass": pilot_pass,
            "p5_pass": pilot_pass and full_pass, "episodes": rows}


def evaluate(checkpoint, output, scope, video):
    import numpy as np
    import torch

    from evaluation.backpack_rollout import physical_episode
    from evaluation.tracking_metrics import render_episode, track_metrics
    from training.check_backpack import BAG

    saved = json.loads((checkpoint / "configuration.json").read_text())
    cfg = saved["config"]
    protocol = saved["evaluation_protocol"] if "evaluation_protocol" in saved else json.loads(PROTOCOL.read_text())
    clips = eval_inputs(cfg, scope)
    put_json(output / "protocol.json", protocol)
    put_json(output / "inputs.json", clips)
    control = json.loads((ROOT / cfg["control_manifest"]).read_text())
    (output / "episodes").mkdir()
    with loaded_checkpoint(checkpoint, output, eval_clips=clips, seed=protocol["seed"],
                           episode_length_s=protocol["episode_limit_s"]) as (runner, meta):
        env = runner.env.unwrapped
        model = env.sim.mj_model
        layout = meta["layout"]
        assert torch.count_nonzero(env.scene.env_origins) == 0
        assert np.isclose(model.body(BAG).mass.item(), 4.1)
        assert np.isclose(model.body_mass.sum(), 37.441142)
        assert list(model.opt.gravity) == protocol["gravity_m_s2"]
        assert protocol["root_pose_velocity_and_joint_jitter"] == 0 and not protocol["proprio_noise"]
        assert not env.cfg.observations["actor"].enable_corruption
        runner.policy_learner.actor.eval()
        runner._representation._proprio_noise_bounds.zero_()
        context = runner._sim_context.read(env)
        put_json(output / "environment.json", {
            "seed": protocol["seed"], "auto_reset": env.cfg.auto_reset,
            "step_dt_s": env.step_dt, "max_episode_steps": env.max_episode_length,
            "payload_kg": model.body(BAG).mass.item(), "robot_mass_kg": model.body_mass.sum().item(),
            "context_layout": layout["sim_context"], "normalized_context": context[0].tolist(),
            "physical_context": (context * runner._sim_context.scale + runner._sim_context.mean)[0].tolist(),
            "startup_events": meta["env"]["events"], "timing": protocol["timing"],
            "termination": {k: v["params"] for k, v in meta["env"]["terminations"].items()},
        })
        rows = []
        for clip in clips:
            start = perf_counter()
            episode = physical_episode(runner, env.max_episode_length,
                                       frame=clip["start"] + protocol["reset_frame"])
            assert not episode["evaluation_step_limit"]
            assert episode["normalized_context"] == context[0].tolist()
            wall_s = perf_counter() - start
            metrics = track_metrics(episode, clip, model, layout, control["joints"],
                                    protocol["torque_saturation_fraction_of_limit"])
            complete = episode["reached_clip_end_without_failure"] and not episode["time_out"]
            steps = episode["step_count"]
            last_frame = episode["records"][-1]["reference_before"] - clip["start"]
            if complete:
                assert steps == clip["frames"] and last_frame == clip["frames"] - 1
            name = clip["clip_id"]
            summary = {
                "clip_id": name, "split": clip["split"], "category": clip["category"],
                "seed": protocol["seed"], "checkpoint": str(checkpoint), "protocol": protocol["protocol"],
                "frames": clip["frames"], "steps": steps, "seconds": steps * env.step_dt,
                "last_reference_frame": last_frame, "complete": complete,
                "termination": ",".join(k for k, flag in episode["termination_terms"].items() if flag),
                "pelvis_mean_m": metrics["pelvis_position_error_m"]["mean"],
                "joint_mae_rad": metrics["joint_absolute_error_rad"]["mean"],
                "rollout_wall_s": wall_s,
            }
            rows.append(summary)
            put_json(output / "episodes" / f"{name}.json", {
                **summary, "clip": clip, "metrics": metrics, "rollout": episode,
            })
            print(name, steps, summary["termination"], summary["pelvis_mean_m"], summary["joint_mae_rad"], flush=True)
        report = summarize(rows, protocol)
        put_json(output / "report.json", report)
        with (output / "episodes.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        if video:
            picked = [rows[0]]
            for passed in (True, False):
                match = next((r for r in rows if r["complete"] is passed), None)
                if match is not None and match not in picked:
                    picked.append(match)
            clips_by_id = {clip["clip_id"]: clip for clip in clips}
            for row in picked:
                name = row["clip_id"]
                item = json.loads((output / "episodes" / f"{name}.json").read_text())
                render_episode(output / f"{name}.mp4", model, clips_by_id[name],
                               item["rollout"]["records"], protocol["video_fps"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--scope", default="pilot", help="pilot, full, or a P3 clip ID")
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--label", default="p5")
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve(strict=True)
    if (not checkpoint.is_relative_to(RUNS) or checkpoint.parent.name != "checkpoints"
            or not all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", x) for x in (args.label, args.scope))):
        parser.error("Expected a local snapshot and a simple scope and label")
    run = checkpoint.parent.parent
    output = run / f"evaluation-{args.label}-{checkpoint.name}-{args.scope}"
    output.mkdir(exist_ok=False)
    cache = run / "evaluation-cache"
    cache.mkdir(exist_ok=True)
    configure_process(output, warp_cache=(run / "warp-cache").resolve(), compiler_cache=cache)
    evaluate(checkpoint, output, args.scope, args.video)


if __name__ == "__main__":
    main()
