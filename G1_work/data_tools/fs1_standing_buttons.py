"""Review and publish G1 button and switch references."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import json
from pathlib import Path
import shutil

import numpy as np

from data_tools.bones_seed import euler_xyz, joint_names, put_json
from data_tools.fs1_publish import write_ledger
from data_tools.fs1_screen import Geometry, classify, exact_resample, validate_arrays
from data_tools.fs2_motions import RELEASE, capacity_config, load_prepared, records, write_ordered
from training.p4_config import ROOT

FS1_RUN = Path("runs/bones-full-20261125-fs1-v1")
PROTOCOL = Path("configs/data/bones_seed_fs0_v2.json")
STANDING_VERSION = "50hz-full-v2"
BUTTON_VERSION = "50hz-full-v3"
SPLITS = ("train", "tuning_validation", "independent_test", "historical_validation")
PROP_REVIEW = "external_support_or_prop_requires_review"
INDEX_FIELDS = (
    "stable_id", "member_path", "actor_uid", "component_id", "original_take_key",
    "output_path", "output_frames", "output_span_s", "source_span_s",
)


def pose_observations(scene, arrays, mirror):
    import mujoco

    hand = scene.model.body("robot/" + ("left" if mirror else "right") + "_wrist_yaw_link").id
    pelvis = arrays["root_pos_w"]
    feet = []
    wrist = []
    for pos, quat, joints in zip(pelvis, arrays["root_quat_w"], arrays["joint_pos"], strict=True):
        scene.data.qpos[scene.root] = np.r_[pos, quat]
        scene.data.qpos[scene.qadr] = joints
        mujoco.mj_kinematics(scene.model, scene.data)
        feet.append(scene.data.geom_xpos[scene.feet, :2].copy())
        wrist.append(scene.data.xpos[hand].copy())
    wrist = np.asarray(wrist)
    feet = np.asarray(feet)
    peak = int(np.linalg.norm(wrist - wrist[0], axis=1).argmax())
    return {
        "pelvis_peak_horizontal_m": float(np.linalg.norm(pelvis[:, :2] - pelvis[0, :2], axis=1).max()),
        "foot_capsule_peak_horizontal_m": float(np.linalg.norm(feet - feet[0], axis=2).max()),
        "active_hand": "left" if mirror else "right",
        "wrist_peak_distance_frame": peak,
        "wrist_peak_distance_m": float(np.linalg.norm(wrist[peak] - wrist[0])),
        "wrist_peak_rise_m": float(wrist[:, 2].max() - wrist[0, 2]),
        "wrist_final_distance_m": float(np.linalg.norm(wrist[-1] - wrist[0])),
    }


def required_floor_lift(row, foot_limit):
    needed = 0.0
    for measurement in row["geometry"].values():
        foot_raise = foot_limit - min(measurement["minimum_foot_height_m"])
        other_raise = max((v["depth_m"] for v in measurement["non_foot_ground_contacts"].values()), default=0.0)
        needed = max(needed, foot_raise, other_raise)
    # An extra millimeter leaves room for rounding at the geometry limits.
    return needed + 0.001 if needed > 0 else 0.0


def measure_grids(geometry, grids, layer):
    measurements, heights = {}, {}
    for rate, grid in grids.items():
        measurements[rate], heights[rate] = geometry.measure(
            *grid, layer["grounded_pose_checks"], layer["review_only"])
    return measurements, heights


def review(run, expanded):
    protocol = json.loads(PROTOCOL.read_text())
    names = joint_names()
    geometry = Geometry(FS1_RUN / "fs1_geometry.so", Path(protocol["robot_xml"]), names)
    layer = protocol["screening"]["layer_2"]
    rules = layer | {"review_triggers": protocol["screening"]["layer_1"]["review_triggers"]}
    stance_clearance = layer["review_only"]["stationary_clearance_m_gt"]
    proposals = []
    references = run / "reviewed-references"
    references.mkdir(exist_ok=False)
    candidates = list(records(run / "candidates.jsonl"))
    by_id = {row["stable_id"]: row for row in candidates}
    foot_limit = layer["hard_reject_either_grid"]["foot_min_ground_distance_m_lt"]
    for row in candidates:
        member = run / "raw" / row["member_path"]
        assert member.stat().st_size == row["member_bytes"], member
        source, arrays, timing_report = exact_resample(member.read_bytes(), names, row["source_frames"])
        validate_arrays(arrays, names, row["output_frames"], protocol["time_and_arrays"])
        grids = {
            "120hz": (source[:, 1:4] * .01, euler_xyz(source[:, 4:7]), np.deg2rad(source[:, 7:]), 120),
            "50hz": (arrays["root_pos_w"], arrays["root_quat_w"], arrays["joint_pos"], 50),
        }
        measured, heights = measure_grids(geometry, grids, layer)
        original_status, original_reasons = classify(row["metadata"], row["source_issues"], measured, rules)
        assert (original_status, original_reasons, measured) == (
            row["screen_status"], row["reasons"], row["geometry"]), member
        assert timing_report["input_frame_index"] == row["source_frame_index_inclusive"], member
        floor_lift = 0.0
        if expanded:
            peer = by_id[row["mirror_peer_id"]]
            floor_lift = max(required_floor_lift(row, foot_limit), required_floor_lift(peer, foot_limit))
        if floor_lift:
            # A constant height offset preserves velocities, angles and temporal spacing.
            grids["120hz"][0][:, 2] += floor_lift
            arrays["root_pos_w"][:, 2] += floor_lift
            measured, heights = measure_grids(geometry, grids, layer)
            validate_arrays(arrays, names, row["output_frames"], protocol["time_and_arrays"])
        status, reasons = classify(row["metadata"], row["source_issues"], measured, rules)
        both_feet = {rate: values.max(axis=0).tolist() for rate, values in heights.items()}
        clearances_ok = all(max(values) <= stance_clearance for values in both_feet.values())
        clean_geometry = all(not result["non_foot_ground_contacts"] and not result["backpack_contacts"]
                             and result["floating_frames"] == 0 for result in measured.values())
        posture = pose_observations(geometry.scene, arrays, row["is_mirror"])
        proposal = (status == "quarantined" and reasons == [PROP_REVIEW]
                    and (expanded or clearances_ok) and clean_geometry)
        filename = f'{row["member_ordinal"]:06d}.npz'
        np.savez_compressed(references / filename, **arrays)
        proposals.append({
            "stable_id": row["stable_id"], "member_path": row["member_path"], "actor_uid": row["actor_uid"],
            "component_id": row["component_id"], "family": row["metadata"]["content_name"].removesuffix("_M"),
            "original_take_key": row["original_take_key"], "is_mirror": row["is_mirror"],
            "mirror_peer_id": row["mirror_peer_id"], "reference": filename,
            "source_description": row["metadata"]["content_technical_description"],
            "original_status": original_status, "original_reasons": original_reasons,
            "screen_recheck_reasons": reasons, "root_vertical_lift_m": floor_lift,
            "max_sole_height_m": both_feet, "geometry": measured, "pose": posture,
            "proposed_as_pose_reference": proposal, "frames": row["output_frames"],
        })
    put_json(run / "review.json", proposals)


def split_maps(source):
    actors, components, takes, ids = {}, {}, {}, {}
    for split in SPLITS:
        for row in records(source / f"{split}.jsonl"):
            for table, key in ((actors, row["actor_uid"]), (components, row["component_id"]),
                               (takes, tuple(row["original_take_key"])), (ids, row["stable_id"])):
                assert table.setdefault(key, split) == split, key
    return actors, components, takes, ids


def publish(run, base, output):
    source = base / "release"
    version = output.name
    expanded = version == BUTTON_VERSION
    approvals = json.loads((run / "approved-families.json").read_text())
    approved_families = set(approvals["families"])
    review_rows = json.loads((run / "review.json").read_text())
    proposals = {row["stable_id"]: row for row in review_rows}
    candidates = list(records(run / "candidates.jsonl"))
    assert {row["stable_id"] for row in candidates} == set(proposals)
    assert approved_families <= {row["family"] for row in review_rows}
    accepted = {
        row["stable_id"] for row in review_rows if row["family"] in approved_families
        and row["proposed_as_pose_reference"] and proposals[row["mirror_peer_id"]]["proposed_as_pose_reference"]
    }
    assert accepted and all(proposals[key]["mirror_peer_id"] in accepted for key in accepted)
    for key in accepted:
        row = proposals[key]
        peer = proposals[row["mirror_peer_id"]]
        assert (row["actor_uid"], row["component_id"], row["family"]) == (
            peer["actor_uid"], peer["component_id"], peer["family"])
        assert row["is_mirror"] != peer["is_mirror"] and peer["mirror_peer_id"] == key
    assert not output.exists()
    pending = output.with_name(output.name + ".pending")
    pending.mkdir(exist_ok=False)
    clips_name = "button-actions" if expanded else "standing-button"
    clips_dir = pending / clips_name
    clips_dir.mkdir()
    release = pending / "release"
    release.mkdir()

    actors, components, takes, ids = split_maps(source)
    added, by_split = {}, defaultdict(list)
    for row in candidates:
        key = row["stable_id"]
        if key not in accepted:
            continue
        split = actors[row["actor_uid"]]
        assert components[row["component_id"]] == split
        assert takes.get(tuple(row["original_take_key"]), split) == split
        assert key not in ids
        assert (row["metadata"]["content_horizontal_move"].strip() == "0"
                or expanded and "crossroad_button_press" in row["member_path"])
        assert split != "train" or not row["historical_validation_group"]
        assert split != "independent_test" or not row["historically_exposed_group"]
        item = proposals[key]
        reference = clips_dir / item["reference"]
        shutil.copyfile(run / "reviewed-references" / item["reference"], reference)
        with np.load(reference, allow_pickle=False) as saved, np.load(
                run / "reviewed-references" / item["reference"], allow_pickle=False) as review_file:
            assert set(saved.files) == set(review_file.files)
            for field in review_file.files:
                np.testing.assert_array_equal(saved[field], review_file[field])
        ready = row | {
            "screening_version": version, "screen_status": "eligible", "split": split, "reasons": [],
            "geometry": item["geometry"],
            "output_path": str((output / clips_name / reference.name).relative_to(ROOT)),
            "output_bytes": reference.stat().st_size,
            "review_evidence": {
                "scope": "button and switch whole-body pose reference",
                "review": str(run / "review.json"), "decision": str(run / "approved-families.json"),
                "original_reasons": row["reasons"], "pose_measurement": item["pose"],
                "root_vertical_lift_m": item["root_vertical_lift_m"],
            },
        }
        added[key] = ready
        by_split[split].append(ready)
    assert len(added) == len(accepted)
    write_ledger(release, (added.get(row["stable_id"], row) for row in records(source / "segments.jsonl")))

    for split in SPLITS:
        for suffix in ("txt", "jsonl"):
            shutil.copyfile(source / f"{split}.{suffix}", release / f"{split}.{suffix}")
        with ExitStack() as context:
            paths = context.enter_context((release / f"{split}.txt").open("a"))
            index = context.enter_context((release / f"{split}.jsonl").open("a"))
            for item in by_split[split]:
                paths.write(item["output_path"] + "\n")
                index.write(json.dumps({name: item[name] for name in INDEX_FIELDS}, ensure_ascii=False) + "\n")
    for suite in source.glob("*_natural_long_walk.json"):
        shutil.copyfile(suite, release / suite.name)
    split_maps(release)
    totals = {}
    for split in SPLITS:
        manifest = list(records(release / f"{split}.jsonl"))
        paths = (release / f"{split}.txt").read_text().splitlines()
        assert paths == [row["output_path"] for row in manifest] and len(paths) == len(set(paths))
        totals[split] = {
            "segments": len(manifest), "frames": sum(row["output_frames"] for row in manifest),
            "added_segments": len(by_split[split]), "added_frames": sum(row["output_frames"] for row in by_split[split]),
            "added_actors": sorted({row["actor_uid"] for row in by_split[split]}),
        }
    terminal_counts = Counter()
    owners = set(added)
    for row in records(release / "segments.jsonl"):
        terminal_counts[row["screen_status"]] += 1
        if row["stable_id"] in owners:
            owners.remove(row["stable_id"])
            assert row == added[row["stable_id"]]
    assert not owners and sum(terminal_counts.values()) == 142220
    assert sum(info["segments"] for info in totals.values()) == terminal_counts["eligible"]
    report = {
        "version": version, "revisions": {"source_publication": str(source), "new_publication": str(output / "release")},
        "accepted_as": "button and switch whole-body pose references", "review": str(run / "review.json"),
        "approval": str(run / "approved-families.json"), "checked_candidates": len(candidates),
        "original_and_mirror_stay_in_same_split": True, "splits": totals, "terminal_counts": terminal_counts,
        "added_family_counts": {split: Counter(proposals[row["stable_id"]]["family"] for row in by_split[split])
                                for split in SPLITS},
    }
    if expanded:
        focus_ids = set((run / "focus-stable-ids.txt").read_text().splitlines())
        focus = [row for row in records(release / "eligible.jsonl") if row["stable_id"] in focus_ids]
        assert {row["stable_id"] for row in focus} == focus_ids
        counts = defaultdict(Counter)
        with (release / "button-actions.jsonl").open("x") as index:
            for row in focus:
                item = {key: row[key] for key in (*INDEX_FIELDS, "split", "category", "movement_tags", "is_mirror")}
                item["action_family"] = row["metadata"]["content_name"].removesuffix("_M")
                item["root_vertical_lift_m"] = row["review_evidence"].get("root_vertical_lift_m", 0)
                index.write(json.dumps(item, ensure_ascii=False) + "\n")
                counts[row["split"]].update(segments=1, frames=row["output_frames"])
        report["button_action_coverage"] = {
            "all_matched_segments_in_release": True,
            "segments": len(focus), "families": len({row["metadata"]["content_name"].removesuffix("_M")
                                                     for row in focus}),
            "index": "button-actions.jsonl", "splits": counts,
        }
    report["raised_reference_segments"] = {
        key: proposals[key]["root_vertical_lift_m"] for key in added if proposals[key]["root_vertical_lift_m"]
    }
    put_json(release / "report.json", report)
    pending.rename(output)
    print(json.dumps(report, indent=2, ensure_ascii=False))


def prepare_train(run, base, output):
    release = output / "release"
    train = list(records(release / "train.jsonl"))
    previous = list(records(base / "release/train.jsonl"))
    assert train[:len(previous)] == previous
    details = {row["stable_id"]: row["category"] for row in records(release / "eligible.jsonl") if row["split"] == "train"}
    assert len(details) == len(train)
    rows = [
        {"clip_id": row["stable_id"], "path": row["output_path"], "frames": row["output_frames"],
         "fps": 50, "source_index": i, "actor_uid": row["actor_uid"], "category": details[row["stable_id"]]}
        for i, row in enumerate(train)
    ]
    write_ordered(run / "prepared-train", capacity_config(), rows)


def verify_train_pack(run, output):
    from types import SimpleNamespace

    import torch
    from mjlab.tasks.tracking.mdp.commands import MotionLoader

    from training.fs2_boundaries import verify_device_arrays

    config, inputs = load_prepared(run / "prepared-train")
    manifest = list(records(output / "release/train.jsonl"))
    assert [(row["clip_id"], row["path"], row["frames"]) for row in inputs["clips"]] == [
        (row["stable_id"], row["output_path"], row["output_frames"]) for row in manifest]
    pack = Path(inputs["packed_motion"])
    report = json.loads((output / "release/report.json").read_text())
    totals = report["splits"]["train"]
    motion = MotionLoader(str(pack), SimpleNamespace(joint_names=inputs["joint_names"]), device=config["device"])
    assert motion.motion_names == [row["stable_id"] for row in manifest]
    assert motion.motion_ends.tolist() == [row["end"] for row in inputs["clips"]]
    assert motion.motion_ends.dtype == torch.int64 and motion.fps == 50
    assert motion.time_step_total == totals["frames"] and len(manifest) == totals["segments"]
    verify_device_arrays(motion, pack, run)
    put_json(output / "READY.json", {
        "version": output.name, "release_report": "release/report.json",
        "training_segments": totals["segments"], "training_frames_50hz": totals["frames"],
        "prepared_training_data": str(run / "prepared-train"),
        "loaded_training_arrays_match_pack": True, "device_verification": str(run / "device-arrays.json"),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("review", "publish", "prepare-train", "verify-train-pack"))
    parser.add_argument("run", type=Path)
    parser.add_argument("--version", choices=(STANDING_VERSION, BUTTON_VERSION), default=STANDING_VERSION)
    args = parser.parse_args()
    expanded = args.version == BUTTON_VERSION
    base = RELEASE.with_name(STANDING_VERSION) if expanded else RELEASE
    output = RELEASE.with_name(args.version)
    if args.mode == "review":
        review(args.run, expanded)
    elif args.mode == "publish":
        publish(args.run, base, output)
    elif args.mode == "prepare-train":
        prepare_train(args.run, base, output)
    else:
        verify_train_pack(args.run, output)


if __name__ == "__main__":
    main()
