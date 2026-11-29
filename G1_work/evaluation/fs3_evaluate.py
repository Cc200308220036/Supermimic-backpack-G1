"""Run the FS3 physical suites using released references and saved weights."""

import argparse
from collections import Counter
import csv
import gzip
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from data_tools.fs2_motions import clip_arrays, records
from training.fs2_capacity import checked_runtime, read_checkpoint_metadata
from training.fs3_data import RELEASE
from training.p4_config import ROOT, configure_process, make_env_cfg, make_runner_cfg, model_layout, put_json

FS0 = ROOT / "configs/eval/bones_seed_fs0_v2.json"
SUITES = ("old", "a022", "tuning", "test", "tuning-buttons", "test-buttons", "button-video")
PHYSICS_MODES = ("paper", "seeded")


def released_clips(suite, protocol, rows=None):
    release = RELEASE / "release"
    split = "tuning_validation" if suite.startswith("tuning") else "independent_test"
    if rows is not None:
        assert rows and suite in {"tuning-buttons", "button-video"}
        if suite == "tuning-buttons":
            assert len(rows) == 28 and all(r["split"] == split for r in rows)
    elif suite.endswith("buttons"):
        rows = [r for r in records(release / "button-actions.jsonl") if r["split"] == split]
        assert len(rows) == {"tuning_validation": 92, "independent_test": 172}[split]
    else:
        data = json.loads((release / (split + "_natural_long_walk.json")).read_text())
        assert data["split"] == split and data["protocol"] == protocol["protocol"]
        rows = data["clips"]
        assert len(rows) == {"tuning_validation": 20, "independent_test": 27}[split]
        assert all(r["source_start_frame"] == 0 for r in rows)
    extra = protocol["new_natural_long_walk"]["episode"]["ordinary_limit_extra_control_steps"]
    clips = []
    for r in rows:
        limit = r["output_frames"] + extra
        assert r.get("ordinary_limit_control_steps", limit) == limit
        evidence = r.get("walking_evidence", {})
        clips.append({
            "clip_id": r["stable_id"], "category": r.get("category", "natural_long_walk"),
            "path": str(ROOT / r["output_path"]), "frames": r["output_frames"], "fps": 50, "split": r.get("split", split),
            "ordinary_limit_control_steps": limit, "component_id": r["component_id"],
            "actor_uid": r["actor_uid"], "action_family": r.get("action_family"),
            "original_take_key": r.get("original_take_key"), "is_mirror": r.get("is_mirror"),
            "speed_band": evidence.get("speed_band"), "transitions": evidence.get("transitions"),
            "walking_median_planar_speed_m_s": evidence.get("walking_median_planar_speed_m_s"),
        })
    return clips


def historical_clips(suite, protocol):
    rules = protocol["p5_regression" if suite == "old" else "p9_long_regression"]
    config = json.loads((ROOT / rules["evaluation_set"]).read_text())
    original = json.loads((ROOT / rules["protocol"]).read_text())
    manifest = json.loads((ROOT / config["data_manifest"]).read_text())
    by_name = {r["npz"]: r for r in manifest["clips"] if r.get("npz")}
    selected = set(config.get("clip_ids", []))
    clips = []
    for split in ("train", "validation"):
        paths = [str(Path(manifest["npz_root"]) / path) for path in manifest[split]]
        listed = config.get("training_list" if split == "train" else "validation_list",
                            "configs/data/bones_seed_validation.txt")
        assert (ROOT / listed).read_text().splitlines() == paths
        for name, path in zip(manifest[split], paths, strict=True):
            r = by_name[name]
            if selected and r["clip_id"] not in selected:
                continue
            clips.append({
                "clip_id": r["clip_id"], "path": str(ROOT / path), "frames": r["frames"],
                "category": r["category"], "fps": 50, "split": split, "actor_uid": r.get("source_group"),
                "ordinary_limit_control_steps": int(round(original["episode_limit_s"] * 50)),
            })
    if suite == "old":
        assert Counter(c["split"] for c in clips) == {"train": 37, "validation": 11}
    else:
        assert len(clips) == 1 and clips[0]["clip_id"] == rules["clip_id"]
    return clips


def inputs(suite, protocol, joint_names, rows=None):
    clips = historical_clips(suite, protocol) if suite in {"old", "a022"} else released_clips(suite, protocol, rows)
    end = 0
    assert len({c["clip_id"] for c in clips}) == len(clips)
    for c in clips:
        c["start"], c["end"] = end, end + c["frames"]
        end = c["end"]
        clip_arrays(c, joint_names)
    return clips


def button_group(family):
    if family == "neutral_button press":
        return "natural_standing"
    if family.startswith("street_"):
        return "walk_stop_button"
    if "_button_" in family:
        return "button_" + family.split("_button_", 1)[0]
    assert "_lever_" in family
    return "lever_" + family.split("_lever_", 1)[0]


def button_metrics(rows, reference, clip, model):
    import mujoco

    family = clip["action_family"]
    bodies = [model.body(f"robot/{side}_wrist_yaw_link").id for side in ("left", "right")]
    pelvis = model.body("robot/pelvis").id
    data = mujoco.MjData(model)

    def wrist_poses(qpos):
        world, relative = [], []
        for pose in qpos:
            data.qpos[:] = pose
            mujoco.mj_kinematics(model, data)
            wrist = data.xpos[bodies]
            world.append(wrist.copy())
            relative.append((wrist - data.xpos[pelvis]) @ data.xmat[pelvis].reshape(3, 3))
        return np.asarray(world), np.asarray(relative)

    after = np.asarray([r["after_qpos"] for r in rows])
    target_indices = np.minimum(np.arange(1, len(rows) + 1), len(reference) - 1)
    actual = np.concatenate((np.asarray([rows[0]["before_qpos"]]), after))
    target = np.concatenate((reference[:1], reference[target_indices]))
    actual_world, actual_relative = wrist_poses(actual)
    target_world, target_relative = wrist_poses(target)
    _, full_relative = wrist_poses(reference)
    reach = np.linalg.norm(full_relative - full_relative[:1], axis=2)
    peak, side = np.unravel_index(reach.argmax(), reach.shape)
    errors_world = np.linalg.norm(actual_world - target_world, axis=2)
    errors_relative = np.linalg.norm(actual_relative - target_relative, axis=2)
    actual_speed = np.linalg.norm(np.diff(actual[:, :2], axis=0), axis=1) / 0.02
    target_speed = np.linalg.norm(np.diff(target[:, :2], axis=0), axis=1) / 0.02
    still = target_speed <= 0.10
    jointly_still = actual_speed[still] <= 0.10
    peak_executed = peak < len(actual_relative)
    final_offset = np.linalg.norm(actual_relative[-1, side] - actual_relative[0, side])
    peak_offset = np.linalg.norm(actual_relative[peak, side] - actual_relative[0, side]) if peak_executed else None
    for i, row in enumerate(rows, 1):
        row.update(wrist_xyz_m=actual_world[i].tolist(), reference_wrist_xyz_m=target_world[i].tolist(),
                   wrist_xyz_pelvis_m=actual_relative[i].tolist(),
                   reference_wrist_xyz_pelvis_m=target_relative[i].tolist())
    for i, row in enumerate(rows):
        row.update(pelvis_horizontal_speed_m_s=float(actual_speed[i]),
                   reference_pelvis_horizontal_speed_m_s=float(target_speed[i]))
    return {
        "group": button_group(family), "action_family": family, "active_wrist": ("left", "right")[side],
        "reference_still_control_steps": int(still.sum()),
        "pelvis_still_fraction_on_reference_still_steps": float(jointly_still.mean()) if still.any() else None,
        "last_half_second_pelvis_speed_m_s": float(actual_speed[-25:].mean()),
        "last_half_second_reference_pelvis_speed_m_s": float(target_speed[-25:].mean()),
        "wrist_world_mean_error_m": float(errors_world[1:, side].mean()),
        "wrist_pelvis_mean_error_m": float(errors_relative[1:, side].mean()),
        "wrist_final_error_pelvis_m": float(errors_relative[-1, side]),
        "reference_peak_frame": int(peak), "reference_peak_reached": bool(peak_executed),
        "wrist_world_error_at_reference_peak_m": float(errors_world[peak, side]) if peak_executed else None,
        "actual_pelvis_height_at_peak_m": float(actual[peak, 2]) if peak_executed else None,
        "reference_pelvis_height_at_peak_m": float(reference[peak, 2]),
        "pelvis_height_delta_at_peak_m": float(actual[peak, 2] - reference[peak, 2]) if peak_executed else None,
        "actual_squat_depth_at_peak_m": float(actual[0, 2] - actual[peak, 2]) if peak_executed else None,
        "reference_squat_depth_at_peak_m": float(reference[0, 2] - reference[peak, 2]),
        "reference_peak_excursion_m": float(reach[peak, side]),
        "actual_excursion_at_reference_peak_m": float(peak_offset) if peak_executed else None,
        "actual_final_offset_from_initial_wrist_m": float(final_offset),
        "reference_final_offset_from_initial_wrist_m": float(reach[-1, side]),
        "actual_recovery_from_peak_m": float(peak_offset - final_offset) if peak_executed else None,
        "reference_recovery_from_peak_m": float(reach[peak, side] - reach[-1, side]),
    }


def report_episodes(runner, suite, seed, clips, traces, context, output, protocol, checkpoint, elapsed):
    from evaluation.tracking_metrics import reference_poses, track_metrics

    meta = read_checkpoint_metadata(checkpoint)
    control = json.loads((ROOT / meta["config"]["control_manifest"]).read_text())
    p9 = json.loads((ROOT / protocol["p9_long_regression"]["protocol"]).read_text())
    model = runner.env.unwrapped.sim.mj_model
    trace_dir = output / "episodes"
    trace_dir.mkdir()
    rows = []
    for index, (clip, trace) in enumerate(zip(clips, traces, strict=True)):
        flags = trace[-1]["termination_terms"]
        failure = any(x for term, x in flags.items() if term not in {"motion_end", "time_out"})
        complete = flags["motion_end"] and not flags["time_out"] and not failure
        assert not complete or len(trace) == clip["frames"]
        metrics = track_metrics({"records": trace}, clip, model, meta["layout"], control["joints"],
                                p9["torque_saturation_fraction_of_limit"])
        button = button_metrics(trace, reference_poses(clip), clip, model) if clip.get("action_family") and (
            suite.endswith("buttons") or suite == "button-video") else {}
        file = f"episodes/{index:03d}.json.gz"
        row = {
            "clip_id": clip["clip_id"], "split": clip["split"], "category": clip["category"], "seed": seed,
            "frames": clip["frames"], "steps": len(trace), "seconds": len(trace) * 0.02,
            "complete": complete, "termination_terms": flags, "failure_seconds": len(trace) * 0.02 if failure else None,
            "pelvis_mean_m": metrics["pelvis_position_error_m"]["mean"],
            "pelvis_horizontal_mean_m": metrics["pelvis_horizontal_error_m"]["mean"],
            "pelvis_horizontal_final_m": metrics["pelvis_horizontal_final_m"],
            "pelvis_height_mean_abs_m": metrics["pelvis_height_error_m"]["mean"],
            "joint_mae_rad": metrics["joint_absolute_error_rad"]["mean"],
            "contact_events": metrics["foot_ground_contact_steps"], "component_id": clip.get("component_id"),
            "ordinary_limit_control_steps": clip["ordinary_limit_control_steps"],
            "reference_path": clip["path"], "actor_uid": clip.get("actor_uid"),
            "original_take_key": clip.get("original_take_key"), "is_mirror": clip.get("is_mirror"),
            "speed_band": clip.get("speed_band"), "transitions": clip.get("transitions"),
            "duration_s": clip["frames"] / 50, "trace": file, **button,
        }
        payload = {"summary": row, "clip": clip, "metrics": metrics, "rollout": trace}
        with gzip.open(output / file, "wb", compresslevel=2) as stream:
            stream.write(json.dumps(payload, allow_nan=False, separators=(",", ":")).encode())
        rows.append(row)
    put_json(output / "report.json", {
        "suite": suite, "seed": seed, "checkpoint": str(checkpoint), "physical_startup_context": context,
        "rollout_wall_s": elapsed, "complete": sum(r["complete"] for r in rows), "episodes": rows,
    })
    with (output / "episodes.csv").open("w", newline="") as stream:
        csv_rows = csv.DictWriter(stream, fieldnames=list(rows[0]))
        csv_rows.writeheader()
        csv_rows.writerows(rows)


def evaluate(output, suite, seed, checkpoints, *, serial=False, rows=None, live_video_dir=None, physics=None):
    import torch
    from supermimic.runners.supermimic_runner import SuperMimicRunner
    from supermimic.scripts.train_utils import create_env, setup_device

    from evaluation.backpack_rollout import physical_episode
    from evaluation.fs3_rollout import (
        BatchRecorder, paper_startup_conditions, rollouts, set_startup_conditions, startup_conditions,
    )
    from training.backpack_task import TASK_ID
    from training.check_checkpoint import restore_weights
    from training.p4_runner import PhysicalRecorder

    protocol = json.loads(FS0.read_text())
    saved = read_checkpoint_metadata(checkpoints[0])
    checked_runtime(saved)
    config = saved["config"]
    physics = physics if physics is not None else config.get("evaluation_physics", "seeded")
    if physics not in PHYSICS_MODES:
        raise ValueError(f"Unknown evaluation physics: {physics}")
    clips = inputs(suite, protocol, saved["layout"]["joint_names"], rows)
    put_json(output / "inputs.json", clips)
    serial = serial or suite in {"a022", "button-video"}
    cfg = dict(config, seed=seed, motion_sampling_mode="start")
    runner_cfg = make_runner_cfg(cfg, saved["profile"], "fs3-evaluation")
    device = setup_device(cfg["device"])
    # The environment takes ceil(seconds / dt). Round toward zero so an
    # integral requested horizon cannot gain a step through binary rounding.
    limit = float(np.nextafter(max(c["ordinary_limit_control_steps"] for c in clips) * 0.02, 0.0))
    recorder = PhysicalRecorder if serial else BatchRecorder
    env_cfg = make_env_cfg(cfg, clips, episode_length_s=limit, recorder=recorder)
    put_json(output / "conditions.json", {
        "protocol": protocol["protocol"], "protocol_file": str(FS0), "suite": suite, "seed": seed,
        "physical_step_s": 0.005, "control_step_s": 0.02, "first_reference_frame": 0,
        "robot_xml": str((ROOT / cfg["robot_xml"]).resolve()), "physics": physics,
        "seeded_startup_world_copied": not serial and physics == "seeded",
        "reference_workspace": str(RELEASE if suite not in {"old", "a022"} else ROOT / "configs/eval"),
        "checkpoint_order": [str(path) for path in checkpoints],
    })
    if not serial and physics == "seeded":
        wrapped = create_env(env_cfg, 1, device)
        single = wrapped
        try:
            conditions = startup_conditions(single.unwrapped)
            cfg_batch = make_env_cfg(cfg, clips, episode_length_s=limit, recorder=recorder)
            wrapped = create_env(cfg_batch, len(clips), device)
            set_startup_conditions(wrapped.unwrapped, conditions)
        finally:
            single.close()
    else:
        wrapped = create_env(env_cfg, 1 if serial else len(clips), device)
    try:
        if physics == "paper":
            env = wrapped.unwrapped
            set_startup_conditions(env, paper_startup_conditions(env))
        runner = SuperMimicRunner(wrapped, runner_cfg, TASK_ID, registry_name=None, device=device)
        assert model_layout(runner) == saved["layout"]
        assert runner.motion.motion_ends.tolist() == [c["end"] for c in clips]
        for checkpoint in checkpoints:
            meta = read_checkpoint_metadata(checkpoint)
            assert meta["layout"] == saved["layout"] and meta["versions"] == saved["versions"]
            name = checkpoint.parent.parent.name + "-" + checkpoint.name
            destination = output / name
            destination.mkdir()
            put_json(destination / "reload.json", {
                "checkpoint": str(checkpoint), "saved_pid": meta["process_id"],
                "process_id": os.getpid(), "fixed_outputs": restore_weights(runner, checkpoint, config=meta["config"]),
            })
            started = perf_counter()
            if serial:
                runner.policy_learner.actor.eval()
                runner._representation._proprio_noise_bounds.zero_()
                assert all(c["ordinary_limit_control_steps"] == wrapped.unwrapped.max_episode_length for c in clips)
                traces = []
                for c in clips:
                    video = None
                    if live_video_dir is not None:
                        from evaluation.live_video import LiveVideo
                        video = LiveVideo(wrapped.unwrapped.sim.mj_model, live_video_dir / (Path(c["clip_id"]).stem + ".mp4"),
                                          checkpoint, seed, suite)
                    try:
                        episode = physical_episode(runner, c["ordinary_limit_control_steps"], frame=c["start"],
                                                   live_video=video, clip_info=c)
                    except Exception as error:
                        if video is not None:
                            video.close(failed=error)
                        raise
                    if video is not None:
                        video.close()
                    traces.append(episode["records"])
                context = runner._sim_context.read(wrapped.unwrapped)
                context = (context * runner._sim_context.scale + runner._sim_context.mean)[0].tolist()
            else:
                traces, context = rollouts(runner, clips)
            elapsed = perf_counter() - started
            report_episodes(runner, suite, seed, clips, traces, context, destination, protocol, checkpoint, elapsed)
            print(suite, seed, name, len(clips), round(elapsed, 2), flush=True)
    finally:
        wrapped.close()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("suite", choices=SUITES)
    parser.add_argument("seed", type=int, choices=(42, 43))
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--serial", action="store_true")
    parser.add_argument("--physics", choices=PHYSICS_MODES, help="Override the saved evaluation physics")
    parser.add_argument("--button-index", type=Path)
    parser.add_argument("--episodes", type=Path)
    parser.add_argument("--live-video-dir", type=Path)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    args = parser.parse_intermixed_args()
    project = ROOT / "runs"
    output = args.output.resolve()
    assert output.is_relative_to(project)
    if args.episodes and args.suite != "button-video" or args.button_index and args.suite != "tuning-buttons":
        parser.error("Explicit lists must match the requested suite")
    if args.suite == "button-video" and not (args.episodes and args.live_video_dir):
        parser.error("button-video requires --episodes and --live-video-dir")
    video_dir = args.live_video_dir.resolve() if args.live_video_dir else None
    if video_dir and (args.suite not in {"button-video", "a022"} or len(args.checkpoints) != 1
                      or not video_dir.is_relative_to(project)):
        parser.error("Live video requires a single checkpoint, a video suite and an output directory under runs")
    rows = list(records(args.button_index)) if args.button_index else None
    if args.episodes:
        manifest = json.loads(args.episodes.read_text())
        rows = manifest["clips"]
        assert rows and manifest["seed"] == args.seed
        assert len({r["stable_id"] for r in rows}) == len(rows)
        names = [Path(r["stable_id"]).stem for r in rows]
        assert len(set(names)) == len(names) and all(n and n not in {".", ".."} for n in names)
    output.mkdir(parents=True, exist_ok=False)
    cache = args.cache.resolve(strict=True)
    configure_process(output, warp_cache=cache / "warp-cache", compiler_cache=cache)
    os.chdir(output)
    checkpoints = [p if p.is_absolute() else ROOT / p for p in args.checkpoints]
    if args.suite == "button-video":
        videos = []
        for row in rows:
            stem = Path(row["stable_id"]).stem
            child = output / stem
            child.mkdir()
            evaluate(child, args.suite, args.seed, checkpoints, rows=[row], live_video_dir=video_dir,
                     physics=args.physics)
            videos.append(dict(clip_id=row["stable_id"], split=row["split"], actor_uid=row["actor_uid"],
                               video=str(video_dir / (stem + ".mp4")),
                               report=str(next(child.glob("*/report.json")))))
        put_json(output / "report.json", dict(suite=args.suite, checkpoint=str(checkpoints[0]), videos=videos))
    else:
        evaluate(output, args.suite, args.seed, checkpoints, serial=args.serial, rows=rows,
                 live_video_dir=video_dir, physics=args.physics)
