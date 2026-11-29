"""Rebuild the paper-scale BONES-SEED set from the local original release."""

import argparse
import csv
import ctypes
from functools import partial
import json
import multiprocessing as mp
import os
from pathlib import Path
import subprocess

import mujoco
import numpy as np

from data_tools.bones_seed import ROOT_COLUMNS, joint_names, motion_path, resample_clip
from training.p4_config import ROOT

RATE = 50
RAW_RATE = 120
SOURCE_COUNT = 142_220
TRAIN_COUNT = 129_514
STOCK_G1 = ROOT.parent / "mjlab_research/src/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml"
# The published supplement does not quantify "upright", "standing height" or "nearly stationary".
UPRIGHT_COS = 0.9  # Used by paper_bones_geometry.c.
STANDING_HEIGHT_M = 0.68
MAX_ROOT_SPEED_M_S = 0.15
MAX_ROOT_ANGULAR_SPEED_RAD_S = 0.35
MAX_JOINT_RMS_SPEED_RAD_S = 0.30


def load_source_rows(metadata):
    with metadata.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    by_path = {motion_path(row["move_g1_path"]): row for row in rows}
    if len(rows) != len(by_path) or len(by_path) != SOURCE_COUNT:
        raise ValueError(f"Expected {SOURCE_COUNT} unique source paths, got {len(rows)}/{len(by_path)}")
    return by_path


def converted_rows(ledger):
    with ledger.open() as stream:
        rows = (json.loads(line) for line in stream)
        return {
            row["member_path"]: (row["output_path"], row["output_frames"])
            for row in rows if row["output_path"] is not None
        }


def build_geometry(directory):
    module = Path(mujoco.__file__).parent
    source = Path(__file__).with_name("paper_bones_geometry.c")
    target = directory / "geometry.so"
    library = module / f"libmujoco.so.{mujoco.__version__}"
    subprocess.run(
        ["cc", "-std=c11", "-O3", "-fPIC", "-shared", "-I", str(module / "include"),
         str(source), str(library), "-o", str(target)],
        check=True,
    )
    return target


def longest_run(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return int(np.max(edges[1::2] - edges[::2], initial=0))


class Geometry:
    def __init__(self, library, names):
        spec = mujoco.MjSpec.from_file(str(STOCK_G1))
        spec.worldbody.add_geom(name="paper_ground", type=mujoco.mjtGeom.mjGEOM_PLANE,
                                size=[0, 0, 0.01])
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.pelvis = self.model.body("pelvis").id
        root_joint = int(self.model.body_jntadr[self.pelvis])
        if self.model.jnt_type[root_joint] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError("Expected a free pelvis")
        self.root = int(self.model.jnt_qposadr[root_joint])
        self.ground = self.model.geom("paper_ground").id
        self.joints = np.array([self.model.joint(name).qposadr.item() for name in names],
                               dtype=np.int32)
        self.feet = np.array([
            self.model.geom(geom).id for geom in range(self.model.ngeom)
            if self.model.geom(geom).name.startswith(("left_foot", "right_foot"))
            and self.model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_CAPSULE
        ], dtype=np.int32)
        if len(self.feet) != 14:
            raise ValueError(f"Expected 14 foot capsules, got {len(self.feet)}")
        self.measure = ctypes.CDLL(str(library)).paper_geometry
        integers = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
        doubles = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        byte_array = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
        self.measure.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, integers, ctypes.c_int, integers, doubles, byte_array, doubles, doubles,
        ]
        self.measure.restype = None

    def statistics(self, arrays):
        position = arrays["root_pos_w"]
        poses = np.column_stack((position, arrays["root_quat_w"],
                                 arrays["joint_pos"])).astype(np.float64)
        still = (
            (position[:, 2] >= STANDING_HEIGHT_M)
            & (np.linalg.norm(arrays["root_lin_vel_w"], axis=1) < MAX_ROOT_SPEED_M_S)
            & (np.linalg.norm(arrays["root_ang_vel_w"], axis=1) < MAX_ROOT_ANGULAR_SPEED_RAD_S)
            & (np.mean(arrays["joint_vel"] ** 2, axis=1) < MAX_JOINT_RMS_SPEED_RAD_S ** 2)
        ).astype(np.uint8)
        lowest = np.empty(len(poses))
        clearance = np.empty(len(poses))
        self.measure(self.model._address, self.data._address, len(poses), self.root, self.pelvis,
                     self.ground, self.joints, len(self.feet), self.feet, poses, still, lowest,
                     clearance)
        return {
            "lowest_link_m": float(lowest.min()),
            "fraction_below_minus_0_08": float(np.mean(lowest < -0.08)),
            "elevated_frames": longest_run(lowest > 0.20),
            "floating_frames": longest_run(clearance > 0.02),
        }


def from_csv(path, expected_frames, names):
    expected = [*ROOT_COLUMNS, *(name + "_dof" for name in names)]
    with path.open("rb") as stream:
        columns = [field.strip() for field in stream.readline().decode("utf-8-sig").strip().split(",")]
        if len(columns) != len(expected) or set(columns) != set(expected):
            raise ValueError(f"Unexpected columns in {path.name}")
        rows = np.loadtxt(stream, delimiter=",", comments=None, ndmin=2)
    if rows.shape != (expected_frames, len(expected)):
        raise ValueError(f"Unexpected source shape {rows.shape}, expected {expected_frames} rows")
    if columns != expected:
        rows = rows[:, [columns.index(name) for name in expected]]
    frame = rows[:, 0]
    if not np.isfinite(rows).all() or frame[0] != int(frame[0]) or np.any(np.diff(frame) != 1):
        raise ValueError(f"Invalid source values in {path.name}")
    arrays, _ = resample_clip(rows, columns, names, RAW_RATE, RATE)
    return arrays


def init_worker(library, names):
    global geometry
    geometry = Geometry(library, names)


def screen_one(item, *, source, references, names):
    member, expected, old = item
    reference = references / Path(member).relative_to("g1/csv").with_suffix(".npz")
    if old:
        reference = ROOT / old[0]
    try:
        if old or reference.is_file():
            with np.load(reference, allow_pickle=False) as file:
                arrays = dict(file)
            if arrays["joint_names"].tolist() != names or arrays["fps"].item() != RATE:
                raise ValueError("Existing trajectory has different joints or sampling rate")
            if old and len(arrays["root_pos_w"]) != old[1]:
                raise ValueError("Existing trajectory has a different frame count")
        else:
            arrays = from_csv(source / member, expected, names)
            pending = reference.with_suffix(".pending.npz")
            np.savez(pending, **arrays)
            pending.replace(reference)
        return {
            "member": member,
            "path": str(reference.relative_to(ROOT)),
            "frames": len(arrays["root_pos_w"]),
            **geometry.statistics(arrays),
        }
    except (OSError, ValueError) as error:
        return {"member": member, "error": str(error)}


def scan(output, source, metadata, ledger, workers):
    rows = load_source_rows(metadata)
    converted = converted_rows(ledger)
    references = output / "references"
    for date in sorted({Path(member).parent.name for member in rows}):
        (references / date).mkdir(parents=True, exist_ok=True)
    library = build_geometry(output)
    cache = output / "scan.jsonl"
    seen = set()
    if cache.is_file():
        with cache.open() as stream:
            seen = {row["member"] for line in stream if not (row := json.loads(line)).get("error")}
    work = [(member, int(row["move_duration_frames"]), converted.get(member))
            for member, row in rows.items() if member not in seen]
    names = joint_names()
    perform = partial(screen_one, source=source, references=references, names=names)
    bad = 0
    with cache.open("a") as stream, mp.Pool(workers, init_worker, (library, names)) as pool:
        for i, row in enumerate(pool.imap_unordered(perform, work, chunksize=16), 1):
            stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
            bad += "error" in row
            if i % 2000 == 0 or i == len(work):
                stream.flush()
                print(f"screened={i + len(seen)}/{len(rows)} errors_this_run={bad}", flush=True)



# See the SONIC file-name filter and the additional examples in Appendix E.
# Match substrings, case insensitively, as the SONIC filter does.
NAME_TERMS = tuple("""
bed bike chair climb com_up_50cm sitting step_on seat table _sit_ sit_ ladder
crutch _bed_ _ride_ scooter stepdown acrobatics_ box_hspu cartwheel 50cm_box_
on_box fall_from handstand_ff_ on_1m form_box off_1m 230m jump_over_obstacle_
lift_crate_come_up_ jump_to_shoulder_roll kozak_dance stair handstand box_jump
monkey_jump safety_roll box_dips walking_on_edge push_obstacle
box_ jump_off_50cm look_over_fence flip_from_wall vault_over
jump_off_front_50cm jump_on_50cm fall_spin_in_air
""".split())
# The hip-hop name describes a dance step.
DANCE_NAME = "dance_hiphop_upstairs_downstairs"
PAPER = {
    "raw_clips": SOURCE_COUNT, "after_name_filter": 129_667,
    "after_geometry_filter": TRAIN_COUNT, "hours": 264.56, "fps": RATE,
}


def geometry_reasons(row):
    return [
        name for name, condition in (
            ("elevated_support", row["elevated_frames"] >= 30),
            ("link_below_minus_0_12_m", row["lowest_link_m"] < -0.12),
            ("persistent_link_below_minus_0_08_m", row["fraction_below_minus_0_08"] > 0.80),
            ("stationary_floating_feet", row["floating_frames"] >= 25),
        ) if condition
    ]


def geometry_proximity(row):
    return max(
        row["elevated_frames"] / 30, -row["lowest_link_m"] / 0.12,
        row["fraction_below_minus_0_08"] / 0.80, row["floating_frames"] / 25,
    )


def group_counts(members):
    counts = dict.fromkeys(("side_rolls", "flips", "fire_in_the_hole", "crossed_legs",
                            "broad_jumps"), 0)
    for member in members:
        name = Path(member).stem.lower()
        counts["side_rolls"] += name.startswith("side_roll_")
        counts["flips"] += name.startswith(("flip_090_", "flip_180_", "flip_360_")) and (
            not name.startswith("flip_360_hero_landing"))
        counts["fire_in_the_hole"] += name.startswith("fire_in_the_hole_")
        counts["crossed_legs"] += name.startswith("crossed_legs_")
        counts["broad_jumps"] += name.startswith("broad_jump_")
    return counts


def select(output, metadata, template):
    from collections import Counter
    from data_tools.bones_seed import put_json
    from data_tools.fs2_motions import write_ordered

    source = load_source_rows(metadata)
    with (output / "scan.jsonl").open() as stream:
        geometry = {row["member"]: row for line in stream if not (row := json.loads(line)).get("error")}
    unresolved = sorted(source.keys() - geometry.keys())
    if unresolved:
        raise ValueError(f"{len(unresolved)} source motions remain unreadable, for example {unresolved[:3]}")

    name_terms, measured = {}, {}
    for member, row in source.items():
        name = row["filename"].lower()
        terms = [term for term in NAME_TERMS if term in name]
        if name.startswith(DANCE_NAME):
            terms = [term for term in terms if term != "stair"]
        if terms:
            name_terms[member] = terms
        else:
            reasons = geometry_reasons(geometry[member])
            if reasons:
                measured[member] = reasons

    provisional_count = len(source) - len(name_terms) - len(measured)
    if provisional_count < TRAIN_COUNT:
        raise ValueError(f"Only {provisional_count} motions passed the local name and geometry rules")
    needed = provisional_count - TRAIN_COUNT
    near = (member for member in source if member not in name_terms and member not in measured)
    additional = set(sorted(near, key=lambda m: (-geometry_proximity(geometry[m]), m))[:needed])
    stage_one = set(source) - name_terms.keys()
    selected = sorted(stage_one - measured.keys() - additional)
    if len(selected) != TRAIN_COUNT:
        raise ValueError(f"Expected {TRAIN_COUNT} retained motions, got {len(selected)}")

    pack = output / "data"
    cfg = json.loads(template.read_text())
    for key in ("fs3_collection", "evaluation_protocol", "validation_list"):
        cfg.pop(key, None)
    cfg["evaluation_physics"] = "paper"
    cfg["training_precision"] = "tf32"
    cfg["mujoco_solver"] = {"iterations": 30, "ls_iterations": 50}
    cfg["training_list"] = str((pack / "motions.txt").relative_to(ROOT))
    cfg["data_manifest"] = str((output / "comparison.json").relative_to(ROOT))
    rows = [{
        "clip_id": member, "path": geometry[member]["path"], "fps": RATE,
        "frames": geometry[member]["frames"], "category": source[member]["category"],
        "actor_uid": source[member]["actor_uid"],
        "is_mirror": source[member]["is_mirror"].lower() in {"1", "true"},
    } for member in selected]
    frames = write_ordered(pack, cfg, rows)
    allowed = set(selected)
    with (output / "decisions.jsonl").open("x") as stream:
        for member in sorted(source):
            row = dict(geometry[member], kept=member in allowed)
            if member in name_terms:
                row["name_terms"] = name_terms[member]
            if member in measured:
                row["geometry_rejection"] = measured[member]
            if member in additional:
                row["geometry_rejection"] = ["closest_to_stated_thresholds_for_count"]
                row["geometry_proximity"] = geometry_proximity(row)
            stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")

    published_counts = {
        "side_rolls": 22, "flips": 44, "fire_in_the_hole": 20,
        "crossed_legs": 10, "lying_resting_standing_up": 99,
        "broad_jumps": 24, "dance_routine": 8, "other_motions": 129_287,
    }
    put_json(output / "comparison.json", {
        "paper": PAPER,
        "local": {
            "raw_clips": len(source), "after_name_filter": len(stage_one),
            "after_geometry_filter": len(selected), "frames": frames, "fps": RATE,
            "control_hours": frames / RATE / 3600,
            "timestamp_span_hours": (frames - len(selected)) / RATE / 3600,
            "name_exclusions": len(name_terms),
            "hard_geometry_exclusions": len(measured),
            "additional_geometry_rank_exclusions": len(additional),
            "geometry_reason_counts": dict(Counter(r for group in measured.values() for r in group)),
            "category_counts": dict(Counter(source[m]["category"] for m in selected)),
            "name_group_candidates": group_counts(selected),
            "name_group_candidates_before_geometry": group_counts(stage_one),
        },
        "difference": {
            "after_name_filter": len(stage_one) - PAPER["after_name_filter"],
            "after_geometry_filter": len(selected) - PAPER["after_geometry_filter"],
            "control_hours": frames / RATE / 3600 - PAPER["hours"],
        },
        "paper_groups_appendix_f": published_counts,
        "paper_member_list_available": False,
        "paper_group_membership_available": False,
        "screening": {
            "geometry_robot": str(STOCK_G1.relative_to(ROOT.parent)),
            "training_robot": cfg["robot_xml"],
            "name_terms": NAME_TERMS,
            "dance_name_exception": DANCE_NAME,
            "elevated_height_m": 0.20,
            "elevated_run_frames": 30,
            "single_frame_link_penetration_m": 0.12,
            "persistent_link_penetration_m": 0.08,
            "persistent_link_penetration_fraction": 0.80,
            "floating_foot_clearance_m": 0.02,
            "floating_run_frames": 25,
            "locally_chosen_upright_min_cos": UPRIGHT_COS,
            "locally_chosen_standing_height_m": STANDING_HEIGHT_M,
            "locally_chosen_max_root_speed_m_s": MAX_ROOT_SPEED_M_S,
            "locally_chosen_max_root_angular_speed_rad_s": MAX_ROOT_ANGULAR_SPEED_RAD_S,
            "locally_chosen_max_joint_rms_speed_rad_s": MAX_JOINT_RMS_SPEED_RAD_S,
        },
    })
    print(f"selected={len(selected)} name_pass={len(stage_one)} frames={frames} geometry_drops={len(measured)}",
          flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("ledger", type=Path)
    parser.add_argument("--select", type=Path, metavar="TEMPLATE")
    parser.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.select is None:
        scan(args.output.resolve(), args.source.resolve(), args.metadata, args.ledger, args.workers)
    else:
        select(args.output.resolve(), args.metadata, args.select)


if __name__ == "__main__":
    main()
