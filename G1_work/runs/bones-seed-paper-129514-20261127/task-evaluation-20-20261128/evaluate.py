"""Compare motion-tracking checkpoints on four tasks for the backpack G1."""

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np
import torch

from data_tools.fs2_motions import clip_arrays, records
from evaluation.fs3_evaluate import FS0, released_clips
from evaluation.fs3_rollout import BatchRecorder, paper_startup_conditions, rollouts, set_startup_conditions
from evaluation.tracking_metrics import reference_poses
from supermimic.runners.supermimic_runner import SuperMimicRunner
from supermimic.scripts.train_utils import create_env, setup_device
from training.backpack_task import TASK_ID
from training.check_checkpoint import restore_weights
from training.fs2_capacity import read_checkpoint_metadata
from training.p4_config import ROOT, configure_process, make_env_cfg, make_runner_cfg, model_layout, put_json


OUTPUT = Path(__file__).resolve().parent
DATA = OUTPUT.parent / "data"
TRAIN = OUTPUT.parent / "formal-from-scratch-320000-tf32-solver30-50"
GROUPS = ("walk", "run", "weight_shift", "button")
ROUNDS = list(range(16_000, 320_001, 16_000))


def choose_clips(joint_names):
    protocol = json.loads(FS0.read_text())
    motions = list(records(DATA / "motions.jsonl"))
    by_stem = {Path(row["clip_id"]).stem: row for row in motions}
    walking = released_clips("tuning", protocol)
    walking = sorted(walking, key=lambda row: row["frames"])[4:10]
    for clip in walking:
        clip.update(task="walk", scenario="sustained_walk")

    def from_pack(row, task, scenario):
        return dict(row, task=task, scenario=scenario, path=str(ROOT / row["path"]))

    def by_family(family, task, count):
        eligible = [
            row for row in motions
            if not row["is_mirror"] and Path(row["clip_id"]).stem.startswith(family + "_")
        ]
        chosen = []
        for row in eligible:
            if all(row["actor_uid"] != earlier["actor_uid"] for earlier in chosen):
                chosen.append(row)
            if len(chosen) == count:
                break
        assert len(chosen) == count, family
        return [from_pack(row, task, family) for row in chosen]

    for family in ("walk_forward_start", "walk_forward_stop", "walk_arc_cw_loop"):
        walking.extend(by_family(family, "walk", 2))
    running = [
        clip
        for family in ("jog_forward_start", "jog_forward_loop", "jog_forward_stop", "jog_arc_cw_loop")
        for clip in by_family(family, "run", 3)
    ]
    shift_stems = (
        "idle_to_idle_right_002__A068", "idle_to_idle_right_R_001__A236",
        "idle_to_idle_right_002__A062", "street_waiting_at_crossroad_look_at_light_R_001__A425",
    )
    shifts = [
        from_pack(by_stem[stem + suffix], "weight_shift", "lateral_transfer")
        for stem in shift_stems for suffix in ("", "_M")
    ]
    button_index = ROOT / "runs/bones-buttons-b-20261126-v1/tuning-buttons.jsonl"
    old_buttons = released_clips("tuning-buttons", protocol, list(records(button_index)))
    buttons = [
        dict(row, task="button", scenario=row["action_family"])
        for row in old_buttons if "button" in row["action_family"]
    ]
    clips = walking + running + shifts + buttons
    assert Counter(row["task"] for row in clips) == dict(zip(GROUPS, (12, 12, 8, 16), strict=True))
    start = 0
    for clip in clips:
        clip.update(start=start, end=start + clip["frames"], ordinary_limit_control_steps=clip["frames"] + 1)
        clip_arrays(clip, joint_names)
        start = clip["end"]
    return clips


def landmarks(model, poses):
    data = mujoco.MjData(model)
    root = model.body("robot/pelvis").id
    ankles = [model.body(f"robot/{side}_ankle_roll_link").id for side in ("left", "right")]
    palms = [model.site(f"robot/{side}_palm").id for side in ("left", "right")]
    com, feet, hands = [], [], []
    for pose in poses:
        data.qpos[:] = pose
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        com.append(data.subtree_com[root].copy())
        feet.append(data.xpos[ankles].copy())
        hands.append(data.site_xpos[palms].copy())
    return tuple(map(np.asarray, (com, feet, hands)))


def trajectory_metrics(model, clip, trace, reference, reference_landmarks, reward_ceiling):
    actual = np.asarray([trace[0]["before_qpos"], *[row["after_qpos"] for row in trace]])
    index = np.minimum(np.arange(len(actual)), clip["frames"] - 1)
    com, feet, palms = landmarks(model, actual)
    target_com, target_feet, target_palms = reference_landmarks
    target = reference[index]
    position_error = np.linalg.norm(actual[1:, :2] - target[1:, :2], axis=1)
    speeds = np.linalg.norm(np.diff(actual[:, :2], axis=0), axis=1) / 0.02
    reference_speeds = np.linalg.norm(np.diff(target[:, :2], axis=0), axis=1) / 0.02
    terms = trace[-1]["termination_terms"]
    finished = terms["motion_end"] and not any(terms[key] for key in terms if key != "motion_end")
    if finished:
        assert len(trace) == clip["frames"]
    score = {
        "task": clip["task"], "scenario": clip["scenario"], "clip_id": clip["clip_id"],
        "steps": len(trace), "frames": clip["frames"], "complete": finished, "termination": terms,
        "return": sum(row["reward_real"] for row in trace) / (reward_ceiling * clip["frames"]),
        "pelvis_xy_mean_m": float(position_error.mean()), "pelvis_xy_final_m": float(position_error[-1]),
        "speed_abs_mean_m_s": float(np.abs(speeds - reference_speeds).mean()),
        "end_speed_m_s": float(speeds[-25:].mean()),
    }
    if clip["task"] == "weight_shift":
        axis = target_feet[0, 0, :2] - target_feet[0, 1, :2]
        axis /= np.linalg.norm(axis)
        offset = target_feet[0, :, :2].mean(axis=0)
        ref_signal = (target_com[:, :2] - offset) @ axis
        actual_signal = (com[:, :2] - offset) @ axis
        ground = {model.geom(i).name for i in range(model.ngeom)
                  if model.geom_type[i] == mujoco.mjtGeom.mjGEOM_PLANE}
        support = [set(name.split("/")[1].split("_")[0] for pair in row["foot_contacts"]
                       if ground.intersection(pair["geoms"])
                       for name in pair["geoms"] if name.startswith(("robot/left_foot", "robot/right_foot")))
                   for row in trace]
        score.update(
            lateral_com_error_m=float(np.abs(ref_signal[index] - actual_signal).mean()),
            lateral_com_shift_target_m=float(ref_signal[-25:].mean() - ref_signal[:25].mean()),
            lateral_com_shift_actual_m=float(actual_signal[-25:].mean() - actual_signal[:25].mean()),
            max_foot_xy_displacement_m=float(np.linalg.norm(feet[:, :, :2] - feet[0, :, :2], axis=2).max()),
            both_feet_contact_rate=sum(len(row) == 2 for row in support) / len(support),
        )
    if clip["task"] == "button":
        excursion = np.linalg.norm(
            (target_palms - reference[:, None, :3]) - (target_palms[0] - reference[0, :3]), axis=2
        )
        peak, side = np.unravel_index(int(excursion.argmax()), excursion.shape)
        score.update(
            active_hand=("left", "right")[side], reference_peak_frame=int(peak),
            palm_at_peak_m=float(np.linalg.norm(palms[peak, side] - target_palms[peak, side]))
            if peak < len(palms) else None,
            palm_final_m=float(np.linalg.norm(palms[-1, side] - target_palms[index[-1], side])),
            still_speed_m_s=float(speeds[reference_speeds <= 0.1].mean())
            if np.any(reference_speeds <= 0.1) else None,
        )
    return score


def median(rows, name):
    values = [row[name] for row in rows if row["complete"] and row.get(name) is not None]
    return float(np.median(values)) if values else None


def summarize(results):
    result = {}
    for group in GROUPS:
        rows = [row for row in results if row["task"] == group]
        result[group] = {
            "complete": sum(row["complete"] for row in rows), "total": len(rows),
            "return": float(np.mean([row["return"] for row in rows])),
            "pelvis_xy_mean_m": median(rows, "pelvis_xy_mean_m"),
            "speed_abs_mean_m_s": median(rows, "speed_abs_mean_m_s"),
            "lateral_com_error_m": median(rows, "lateral_com_error_m"),
            "palm_at_peak_m": median(rows, "palm_at_peak_m"),
        }
    return result


def ranking(reports):
    def key(entry):
        groups = tuple(entry["groups"].values())
        rates = [group["complete"] / group["total"] for group in groups]
        return min(rates), sum(rates), np.mean([group["return"] for group in groups]), -entry["round"]
    return sorted(reports, key=key, reverse=True)


def save_rank(reports, name, dst):
    ranked = ranking(reports)
    put_json(dst / f"{name}.json", ranked)
    with (dst / f"{name}.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["rank", "round", *[f"{key}_complete" for key in GROUPS],
                         *[f"{key}_return" for key in GROUPS], "seconds"])
        for i, row in enumerate(ranked, 1):
            writer.writerow([i, row["round"], *[
                f'{row["groups"][key]["complete"]}/{row["groups"][key]["total"]}' for key in GROUPS
            ], *[row["groups"][key]["return"] for key in GROUPS], row["seconds"]])


def evaluate(rounds, dst):
    dst.mkdir(exist_ok=True)
    configure_process(
        dst, warp_cache=OUTPUT.parent / "fp32-cache/warp-cache", compiler_cache=OUTPUT / "tracking"
    )
    first = TRAIN / f"checkpoints/iter-{rounds[0]-1:06d}"
    metadata = read_checkpoint_metadata(first)
    clips = choose_clips(metadata["layout"]["joint_names"])
    put_json(dst / "clips.json", clips)
    cfg = dict(metadata["config"], motion_sampling_mode="start")
    runner_cfg = make_runner_cfg(cfg, metadata["profile"], "task-evaluation")
    limit = math.nextafter(max(clip["ordinary_limit_control_steps"] for clip in clips) * 0.02, 0.0)
    env_cfg = make_env_cfg(cfg, clips, episode_length_s=limit, recorder=BatchRecorder)
    device = setup_device(cfg["device"])
    wrapped = create_env(env_cfg, len(clips), device)
    try:
        env = wrapped.unwrapped
        set_startup_conditions(env, paper_startup_conditions(env))
        runner = SuperMimicRunner(wrapped, runner_cfg, TASK_ID, registry_name=None, device=device)
        assert model_layout(runner) == metadata["layout"]
        model = env.sim.mj_model
        refs = [reference_poses(clip) for clip in clips]
        ref_landmarks = [landmarks(model, reference) for reference in refs]
        reward_ceiling = runner.wm_env.max_step_reward
        put_json(dst / "conditions.json", {
            "rounds": rounds, "clip_counts": dict(Counter(clip["task"] for clip in clips)),
            "solver_iterations": cfg["mujoco_solver"], "foot_friction": 1.0,
            "matches_saved_observation_layout": True, "reference_start_frame": 0,
            "control_step_s": 0.02, "reward_ceiling": reward_ceiling,
            "ranking": "minimum task completion rate, sum of task completion rates, mean task return",
        })
        reports = []
        for round_number in rounds:
            path = dst / f"round-{round_number:06d}.json"
            if path.exists():
                reports.append(json.loads(path.read_text()))
                continue
            checkpoint = TRAIN / f"checkpoints/iter-{round_number-1:06d}"
            saved = read_checkpoint_metadata(checkpoint)
            assert saved["completed_rounds"] == round_number and saved["config"] == metadata["config"]
            assert saved["layout"] == metadata["layout"]
            started = perf_counter()
            checks = restore_weights(runner, checkpoint, config=cfg)
            traces, context = rollouts(runner, clips)
            scores = [trajectory_metrics(model, c, trace, ref, landmarks_ref, reward_ceiling)
                      for c, trace, ref, landmarks_ref in zip(clips, traces, refs, ref_landmarks, strict=True)]
            result = {"round": round_number, "checkpoint": str(checkpoint), "groups": summarize(scores),
                      "seconds": perf_counter() - started, "clips": scores, "context": context, "checks": checks}
            put_json(path, result)
            reports.append(result)
            save_rank(reports, "ranking", dst)
            print(round_number, [group["complete"] for group in result["groups"].values()],
                  [round(group["return"], 4) for group in result["groups"].values()],
                  f'{result["seconds"]:.1f}s', flush=True)
        save_rank(reports, "ranking", dst)
    finally:
        wrapped.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, nargs="+", default=ROUNDS)
    parser.add_argument("--output", type=Path, default=OUTPUT / "tracking")
    args = parser.parse_args()
    evaluate(args.rounds, args.output)
