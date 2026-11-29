"""从两次闭环记录比较按键动作，差值为候选值减初始值。"""
from collections import defaultdict
import gzip
import json
from pathlib import Path
from statistics import fmean

import numpy as np


def _read(path):
    return json.loads(path.read_bytes())


def _trace(report, row):
    with gzip.open(report.parent / row["trace"], "rb") as f:
        payload = json.load(f)
    assert payload["summary"] == row
    records = payload["rollout"]
    assert len(records) == row["steps"]
    assert [r["scored_reference_local_frame"] for r in records] == [
        min(i + 1, row["frames"] - 1) for i in range(len(records))
    ]
    assert records[-1]["termination_terms"] == row["termination_terms"]
    return records


def _metrics(records, summary, ref_z, steps):
    records = records[:steps]
    z0 = records[0]["before_qpos"][2]
    z = np.array([r["after_qpos"][2] for r in records])
    loc = [r["scored_reference_local_frame"] for r in records]
    rz = ref_z[loc]
    idx = {"left":0, "right":1}[summary["active_wrist"]]
    def series(key):
        return np.asarray([r[key][idx] for r in records])
    wrists = series("wrist_xyz_pelvis_m")
    reference_wrists = series("reference_wrist_xyz_pelvis_m")
    relative_error = np.linalg.norm(wrists - reference_wrists, axis=1)
    world_error = np.linalg.norm(series("wrist_xyz_m") - series("reference_wrist_xyz_m"), axis=1)
    still = np.array([r["reference_pelvis_horizontal_speed_m_s"] <= 0.10 for r in records])
    speed = np.array([r["pelvis_horizontal_speed_m_s"] for r in records])
    peak = summary["reference_peak_frame"]
    peak_z = (float(z0 if peak == 0 else z[peak-1]) if peak <= steps else None)
    peak_ref_z = float(ref_z[peak])
    depth = float(z0 - min(z0, z.min()))
    ref_depth = float(ref_z[0] - min(ref_z[0], rz.min()))
    # 手腕路程使用每个物理步后的连续位置，第一步与初始姿态距离另由峰值伸手字段衡量。
    def distance(poses):
        return float(np.linalg.norm(np.diff(poses, axis=0), axis=1).sum())
    return {
        "wrist_pelvis_mean_error_m": float(relative_error.mean()),
        "wrist_world_mean_error_m": float(world_error.mean()),
        "wrist_final_error_pelvis_m": float(relative_error[-1]),
        "wrist_path_after_first_step_m": distance(wrists),
        "reference_wrist_path_after_first_step_m": distance(reference_wrists),
        "wrist_path_length_error_m": distance(wrists)-distance(reference_wrists),
        "squat_depth_m": depth, "reference_squat_depth_m": ref_depth,
        "squat_depth_error_m": depth-ref_depth, "squat_depth_absolute_error_m": abs(depth-ref_depth),
        "pelvis_height_at_reference_wrist_peak_m": peak_z,
        "reference_pelvis_height_at_reference_wrist_peak_m": peak_ref_z,
        "pelvis_height_error_at_reference_wrist_peak_m": None if peak_z is None else peak_z-peak_ref_z,
        "pelvis_height_absolute_error_at_reference_wrist_peak_m": None if peak_z is None else abs(peak_z-peak_ref_z),
        "reference_still_control_steps": int(still.sum()),
        "pelvis_still_fraction_on_reference_still_steps": float((speed[still] <= 0.10).mean()) if still.any() else None,
        "pelvis_mean_m": fmean(r["pelvis_position_error_m"] for r in records),
    }


def _diff(first, second):
    return {key: {"base": first[key], "trial": second[key], "delta":
                  None if first[key] is None or second[key] is None else second[key]-first[key]}
            for key in first}


def _average(rows):
    # 先限制在实际存在的成对测量上，再计算两个版本的均值。
    result = {}
    for section in ("full", "common"):
        result[section] = {}
        for metric in rows[0][section]:
            valid = [r[section][metric] for r in rows if r[section][metric]["delta"] is not None]
            means = {key: fmean(v[key] for v in valid) if valid else None for key in ("base","trial","delta")}
            result[section][metric] = dict(means, n=len(valid))
    return result


def summarize(base_report_path, trial_report_path, rows_by_id):
    base_path, trial_path = Path(base_report_path), Path(trial_report_path)
    base, trial = _read(base_path), _read(trial_path)
    assert base["seed"] == trial["seed"] and base["suite"] == trial["suite"]
    assert base["suite"] in {"test-buttons", "tuning-buttons"}
    ca, cb = (_read(path.parent.parent / "conditions.json") for path in (base_path, trial_path))
    for key in ("seed", "suite", "robot_xml", "protocol", "first_reference_frame", "control_step_s",
                "physical_step_s", "seeded_startup_world_copied", "reference_workspace"):
        assert ca[key] == cb[key], key
    assert ca["control_step_s"] == .02 and ca["first_reference_frame"] == 0
    assert base["physical_startup_context"] == trial["physical_startup_context"]
    rows = [{r["clip_id"]: r for r in result["episodes"]} for result in (base, trial)]
    assert len(rows[0]) == len(base["episodes"]) and len(rows[1]) == len(trial["episodes"])
    assert rows[0].keys() == rows[1].keys()
    pairs = []
    takes = defaultdict(list)
    for cid, a in rows[0].items():
        b, metadata = rows[1][cid], rows_by_id[cid]
        for key in ("clip_id", "reference_path", "frames", "ordinary_limit_control_steps", "split", "seed",
                    "actor_uid","component_id", "group", "active_wrist", "action_family", "reference_peak_frame"):
            assert a[key] == b[key], (cid, key)
        assert (metadata["actor_uid"],metadata["action_family"],metadata["output_frames"],metadata["component_id"]) == (
            a["actor_uid"],a["action_family"],a["frames"],a["component_id"])
        assert Path(a["reference_path"]).is_absolute() and Path(a["reference_path"]).as_posix().endswith("/"+metadata["output_path"].lstrip("/"))
        left, right = _trace(base_path, a), _trace(trial_path, b)
        np.testing.assert_allclose(left[0]["before_qpos"], right[0]["before_qpos"], atol=3e-6, rtol=0)
        with np.load(a["reference_path"], allow_pickle=False) as npz:
            ref = npz["root_pos_w"][:, 2].astype(float)
        common = min(len(left),len(right))
        full_metrics, common_metrics = [], []
        for seq, record in ((left,a),(right,b)):
            metric = _metrics(seq, record, ref, len(seq))
            for k in ("wrist_pelvis_mean_error_m", "wrist_world_mean_error_m", "wrist_final_error_pelvis_m"):
                np.testing.assert_allclose(metric[k], record[k], atol=1e-8, rtol=1e-6)
            common_metrics.append(metric.copy() if common == len(seq) else _metrics(seq, record, ref, common))
            for k in ("actual_final_offset_from_initial_wrist_m", "reference_final_offset_from_initial_wrist_m",
                      "actual_excursion_at_reference_peak_m", "reference_peak_excursion_m",
                      "reference_recovery_from_peak_m","actual_recovery_from_peak_m"):
                metric[k] = record[k]
            metric.update(natural_completion=int(record["complete"]), steps=record["steps"])
            full_metrics.append(metric)
        take = tuple(metadata["original_take_key"])
        pair = {"clip_id":cid, "group":a["group"], "action_family":a["action_family"], "take":list(take),
                "is_mirror":metadata["is_mirror"], "seed":a["seed"], "reference_path":a["reference_path"],
                "common_steps":common, "reference_peak_frame":a["reference_peak_frame"],
                "flags":{"base":a["termination_terms"],"trial":b["termination_terms"]},
                "full":_diff(*full_metrics), "common":_diff(*common_metrics)}
        pairs.append(pair)
        takes[take].append(pair)
    by_take = []
    groups = defaultdict(list)
    for take, clips in takes.items():
        assert len({c["is_mirror"] for c in clips}) == len(clips)
        assert len({c["group"] for c in clips}) == 1
        entry = {"take":list(take), "group":clips[0]["group"], "clips":[c["clip_id"] for c in clips],
                 **_average(clips)}
        by_take.append(entry)
        groups[entry["group"]].append(entry)
    return {"suite":base["suite"], "seed":base["seed"], "base_checkpoint":base["checkpoint"],
            "trial_checkpoint":trial["checkpoint"], "base_report":str(base_path), "trial_report":str(trial_path),
            "paired_clips":pairs, "by_take":by_take, "by_group":{g:_average(t) for g,t in groups.items()},
            "overall":_average(by_take), "delta_definition":"trial minus base",
            "averaging":"每段在各自有效时段和双方共同前缀分别计算。同一原始录制先平均镜像，再对原始录制等权平均。"}
