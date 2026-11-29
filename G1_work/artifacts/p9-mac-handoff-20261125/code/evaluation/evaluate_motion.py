"""Evaluate a local checkpoint using its saved protocol or an explicit evaluation set."""

import argparse
import csv
import json
import re
from pathlib import Path
from time import perf_counter

from training.check_checkpoint import loaded_checkpoint
from training.p4_config import ROOT, RUNS, configure_process, digest, put_json, resolve_inputs

PROTOCOL = ROOT / "configs/eval/p5_tracking.json"


def eval_inputs(config, scope, evaluation_set=None):
    selection = None
    if evaluation_set is not None:
        spec = json.loads(evaluation_set.read_text())
        config = {**config, "data_manifest": spec["data_manifest"], "training_list": spec["training_list"]}
        if "validation_list" in spec:
            config["validation_list"] = spec["validation_list"]
        else:
            config.pop("validation_list", None)
        selection = spec.get("clip_ids")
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
    if selection is not None:
        if scope != "full" or not selection or len(set(selection)) != len(selection):
            raise ValueError("An explicit clip list requires full scope and unique clip IDs")
        by_id = {clip["clip_id"]: clip for clip in candidates}
        candidates = [by_id[name] for name in selection]
    end = 0
    for clip in candidates:
        clip["start"], clip["end"] = end, end + clip["frames"]
        end = clip["end"]
    return candidates


def evaluation_protocol(saved, protocol_path):
    if protocol_path is not None:
        return json.loads(protocol_path.read_text())
    if "evaluation_protocol" in saved:
        return saved["evaluation_protocol"]
    return json.loads(PROTOCOL.read_text())


def validate_reference_window(protocol, clips):
    if protocol.get("require_full_reference_window") and (
        protocol["reset_frame"] != 0
        or protocol["episode_limit_s"] <= max(clip["frames"] / clip["fps"] for clip in clips)
    ):
        raise ValueError("Evaluation must start at frame zero and allow the complete reference")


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
    expected = rules.get("episode_counts", {"train": 37, "validation": 11})
    full_pass = all(groups.get(split, {}).get("episodes", 0) == expected[split]
                    and groups.get(split, {}).get("complete", 0) >= rules[f"{split}_complete_min"]
                    for split in ("train", "validation"))
    accepted = pilot_pass and full_pass
    return {"splits": groups, "pilot": pilot, "pilot_pass": pilot_pass,
            "p5_pass": accepted if "episode_counts" not in rules else False,
            "acceptance_pass": accepted, "episodes": rows}


def evaluate(checkpoint, output, scope, video, *, seed=None, video_clips=(),
             protocol_path=None, evaluation_set=None):
    import numpy as np
    import torch

    from evaluation.backpack_rollout import physical_episode
    from evaluation.tracking_metrics import render_episode, track_metrics
    from training.check_backpack import BAG

    saved = json.loads((checkpoint / "configuration.json").read_text())
    cfg = saved["config"]
    protocol = evaluation_protocol(saved, protocol_path)
    nominal = seed is None or seed == protocol["seed"]
    if not nominal:
        protocol = {**protocol, "seed": seed}
        if "episode_counts" not in protocol["acceptance"]:
            protocol["protocol"] = "p6-startup-seed-v1"
    clips = eval_inputs(cfg, scope, evaluation_set)
    validate_reference_window(protocol, clips)
    clips_by_id = {clip["clip_id"]: clip for clip in clips}
    if set(video_clips) - clips_by_id.keys():
        raise ValueError("Requested video clips must be part of the evaluation scope")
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
        bag = model.body(BAG)
        assert np.isclose(bag.mass.item(), control["payload"]["mass_kg"])
        assert np.isclose(model.body_mass.sum(), 37.441142)
        gpu_mass = float(env.sim.wp_model.body_mass.numpy()[0, bag.id])
        gpu_inertia = env.sim.wp_model.body_inertia.numpy()[0, bag.id]
        np.testing.assert_allclose(gpu_mass, bag.mass.item())
        np.testing.assert_allclose(gpu_inertia, control["payload"]["principal_inertia_kg_m2"])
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
            "physics_dt_s": env.physics_dt, "decimation": env.cfg.decimation,
            "gravity_m_s2": model.opt.gravity.tolist(), "disableflags": int(model.opt.disableflags),
            "warp_payload_kg": gpu_mass, "warp_payload_inertia_kg_m2": gpu_inertia.tolist(),
            "checkpoint_manifest_sha256": digest(checkpoint / "files.json"),
            "nominal_startup_conditions": nominal,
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
                "pelvis_p95_m": metrics["pelvis_position_error_m"]["p95"],
                "joint_p95_rad": metrics["joint_absolute_error_rad"]["p95"],
                "backpack_contact_steps": metrics["backpack_contact_steps"],
                "max_joint_saturation_fraction": max(j["saturation_fraction"] for j in metrics["joints"].values()),
                "max_joint_limit_excess_rad": metrics["max_joint_limit_excess_rad"],
                "min_foot_contact_distance_m": metrics["min_foot_contact_distance_m"],
                "total_reward_real": episode["total_reward_real"],
                "rollout_wall_s": wall_s,
            }
            if "episode_counts" in protocol["acceptance"]:
                summary.update(
                    termination_terms=episode["termination_terms"],
                    failure_seconds=steps * env.step_dt if episode["failure"] else None,
                    pelvis_horizontal_mean_m=metrics["pelvis_horizontal_error_m"]["mean"],
                    pelvis_horizontal_final_m=metrics["pelvis_horizontal_final_m"],
                    left_foot_slide_mean_m_s=(metrics["foot_horizontal_slide_m_s"]["left"] or {}).get("mean"),
                    right_foot_slide_mean_m_s=(metrics["foot_horizontal_slide_m_s"]["right"] or {}).get("mean"),
                )
            rows.append(summary)
            put_json(output / "episodes" / f"{name}.json", {
                **summary, "clip": clip, "metrics": metrics, "rollout": episode,
            })
            print(name, steps, summary["termination"], summary["pelvis_mean_m"], summary["joint_mae_rad"], flush=True)
        report = summarize(rows, protocol)
        report["meets_nominal_thresholds"] = report["acceptance_pass"]
        report["acceptance_pass"] = nominal and report["acceptance_pass"]
        report["p5_pass"] = nominal and report["p5_pass"]
        report["simulated_seconds"] = sum(row["seconds"] for row in rows)
        report["rollout_wall_s"] = sum(row["rollout_wall_s"] for row in rows)
        report["rollout_realtime_factor"] = report["simulated_seconds"] / report["rollout_wall_s"]
        report["torch_peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
        report["torch_peak_reserved_mib"] = torch.cuda.max_memory_reserved() / 2**20
        put_json(output / "report.json", report)
        put_json(output / "anomalies.json", anomaly_index(rows, protocol))
        with (output / "episodes.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        picked = list(video_clips)
        if video and not picked:
            picked = [rows[0]["clip_id"]]
            for passed in (True, False):
                match = next((r for r in rows if r["complete"] is passed), None)
                if match is not None and match["clip_id"] not in picked:
                    picked.append(match["clip_id"])
        videos = {}
        for name in dict.fromkeys(picked):
            item = json.loads((output / "episodes" / f"{name}.json").read_text())
            filename = f"{name}.mp4"
            videos[name] = render_episode(output / filename, model, clips_by_id[name],
                                          item["rollout"]["records"], protocol["video_fps"])
            videos[name].update(file=filename, sha256=digest(output / filename), physics_seconds=item["seconds"])
        if videos:
            put_json(output / "videos.json", videos)


def anomaly_index(rows, protocol):
    rules = protocol["acceptance"]
    results = []
    for row in rows:
        flags = []
        if not row["complete"]:
            flags.append("incomplete")
        if row["clip_id"] == protocol["first_walk"]:
            if row["pelvis_mean_m"] > rules["first_walk_mean_pelvis_position_error_m"]:
                flags.append("pilot_pelvis_error")
            if row["joint_mae_rad"] > rules["first_walk_mean_joint_absolute_error_rad"]:
                flags.append("pilot_joint_error")
        if row["backpack_contact_steps"]:
            flags.append("backpack_contact")
        if row["max_joint_saturation_fraction"]:
            flags.append("actuator_saturation")
        if row["max_joint_limit_excess_rad"]:
            flags.append("joint_limit_excess")
        if flags:
            results.append({**row, "flags": flags, "episode": f"episodes/{row['clip_id']}.json"})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--scope", default="pilot", help="pilot, full, or a P3 clip ID")
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--video-clip", action="append", default=[])
    parser.add_argument("--seed", type=int, help="Override the checkpoint protocol's evaluation startup seed")
    parser.add_argument("--protocol", type=Path, help="Use an explicit evaluation protocol")
    parser.add_argument("--evaluation-set", type=Path, help="Use an independent ordered reference set")
    parser.add_argument("--label", default="p5")
    args = parser.parse_args()
    if args.seed is not None and not 0 <= args.seed <= 2**32 - 1:
        parser.error("Seed must be in [0, 2**32 - 1]")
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
    evaluate(checkpoint, output, args.scope, args.video, seed=args.seed, video_clips=args.video_clip,
             protocol_path=args.protocol, evaluation_set=args.evaluation_set)


if __name__ == "__main__":
    main()
