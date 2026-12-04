"""Append reviewed walking intervals to a packed velocity reference library."""

import argparse
from collections import Counter, defaultdict
from itertools import groupby
import json
from pathlib import Path
import re
import shutil
import tempfile

import numpy as np

from .bones_seed import angular_velocity, interpolate_quat, joint_names, unit_continuous

FIELDS = (
    "root_pos_w", "root_quat_w", "root_lin_vel_w",
    "root_ang_vel_w", "joint_pos", "joint_vel",
)
FPS = 50
COMMAND_FRAMES = 250
EXCERPT = re.compile(r"(.+)@(\d+)-(\d+)")


def read_lines(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def write_line(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def lafan_arrays(path):
    # LAFAN1 G1 uses metres, XYZW quaternions and radians, in the repo's G1 order.
    original = np.loadtxt(path, delimiter=",")
    if original.ndim != 2 or original.shape[1] != 36 or len(original) < 2:
        raise ValueError(f"Invalid LAFAN1 G1 trajectory: {path}")
    # The destination grid is shared by all excerpts from one recording.
    step = 30 / FPS
    sample = np.arange((len(original) - 1) * FPS // 30 + 1) * step
    lower = np.floor(sample).astype(np.int64)
    upper = np.minimum(lower + 1, len(original) - 1)
    fraction = (sample - lower)[:, None]
    values = original[lower] + fraction * (original[upper] - original[lower])
    quat_input = unit_continuous(original[:, [6, 3, 4, 5]])
    quat = interpolate_quat(quat_input[lower], quat_input[upper], fraction)
    pos, joint = values[:, :3], values[:, 7:]
    return {
        "root_pos_w": pos,
        "root_quat_w": quat,
        "root_lin_vel_w": np.gradient(pos, 1 / FPS, axis=0),
        "root_ang_vel_w": angular_velocity(quat, FPS),
        "joint_pos": joint,
        "joint_vel": np.gradient(joint, 1 / FPS, axis=0),
    }


def motion_id(row):
    return f"lafan1/g1/{row['source']}" if row["dataset"] == "LAFAN1" else row["source"]


def build(base, reference, external, holdout, additions, output):
    if output.exists():
        raise FileExistsError(output)
    joint_order = json.loads((base / "joint_names.json").read_text())
    if joint_order != joint_names() or np.load(base / "fps.npy").item() != FPS:
        raise ValueError("Unexpected source joint order or sample rate")
    source_names = json.loads((base / "motion_names.json").read_text())
    source_ends = np.load(base / "motion_ends.npy")
    refs = read_lines(reference)
    excluded = set(json.loads(holdout.read_text())["excluded_sources"])
    manifest_ids = {r["clip_id"] for r in read_lines(external)}
    if len(source_names) != len(source_ends) or len(refs) != len(source_names):
        raise ValueError("The original pack and velocity index differ in length")

    used = defaultdict(list)
    for i, (name, row, length) in enumerate(zip(
        source_names, refs, np.diff(source_ends, prepend=0), strict=True
    )):
        excerpt = EXCERPT.fullmatch(name)
        if excerpt is None:
            raise ValueError(f"Invalid original excerpt: {name}")
        source, lo, hi = excerpt.groups()
        if int(hi) - int(lo) != length or row != {"index": i, "start": 0, "end": length}:
            raise ValueError(f"Original excerpt or reference index differs: {name}")
        used[source].append((int(lo), int(hi)))

    original_sources = set(used)
    selection = json.loads(additions.read_text())
    planned = []
    for row in sorted(selection, key=lambda r: (motion_id(r), r["start"])):
        source = motion_id(row)
        dataset = row["dataset"]
        if dataset not in {"BONES-SEED", "LAFAN1"}:
            raise ValueError(f"Unexpected motion source: {dataset}")
        if dataset == "BONES-SEED" and (row["group"] in excluded or source not in manifest_ids):
            raise ValueError(f"Source is unavailable for the motion matcher: {source}")
        rate = row["source_fps"]
        if rate != (30 if dataset == "LAFAN1" else FPS) or not 0 <= row["start"] < row["end"]:
            raise ValueError(f"Invalid source range: {row}")
        start, end = ((v * FPS + rate - 1) // rate for v in (row["start"], row["end"]))
        if end - start < 2 or any(start < b and a < end for a, b in used[source]):
            raise ValueError(f"Overlapping or too short addition: {source}@{start}-{end}")
        used[source].append((start, end))
        window_count = (end - start + COMMAND_FRAMES - 1) // COMMAND_FRAMES
        cuts = np.linspace(start, end, window_count + 1, dtype=int).tolist()
        planned.append((source, row, cuts))

    if not planned:
        raise ValueError("The addition list is empty")

    source_frames = int(source_ends[-1])
    total = source_frames + sum(cuts[-1] - cuts[0] for _, _, cuts in planned)
    source_arrays = {k: np.load(base / f"{k}.npy", mmap_mode="r") for k in FIELDS}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as stage:
        staged = Path(stage) / output.name
        pack = staged / "packed"
        pack.mkdir(parents=True)
        arrays = {}
        for key, original in source_arrays.items():
            if original.dtype != np.float32 or original.ndim != 2 or len(original) != source_frames:
                raise ValueError(f"Invalid source packed array: {key}")
            arrays[key] = np.lib.format.open_memmap(
                pack / f"{key}.npy", mode="w+", dtype=original.dtype,
                shape=(total, original.shape[1]),
            )
            arrays[key][:source_frames] = original

        windows = list(source_names)
        ends = source_ends.tolist()
        by_source = defaultdict(Counter)
        by_direction = defaultdict(Counter)
        cursor = source_frames
        new_groups = defaultdict(set)
        shutil.copyfile(reference, staged / "velocity-reference.jsonl")
        shutil.copyfile(external, staged / "external-motion-manifest.jsonl")
        with (
            (staged / "velocity-reference.jsonl").open("a") as ref,
            (staged / "external-motion-manifest.jsonl").open("a") as match,
            (staged / "added-motions.jsonl").open("w") as moves,
        ):
            for source, group in groupby(planned, key=lambda item: item[0]):
                entries = list(group)
                first = entries[0][1]
                path = Path(first["source_path"])
                dataset = first["dataset"]
                if any(r["source_path"] != str(path) or r["dataset"] != dataset for _, r, _ in entries):
                    raise ValueError(f"Multiple source files for {source}")
                if dataset == "LAFAN1":
                    values = lafan_arrays(path)
                    if source not in manifest_ids:
                        write_line(match, {"clip_id": source, "category": "Basic Locomotion Neutral",
                                           "path": str(path), "fps": first["source_fps"]})
                else:
                    with np.load(path, allow_pickle=False) as clip:
                        if clip["joint_names"].tolist() != joint_order or clip["fps"].item() != FPS:
                            raise ValueError(f"Joint order or sample rate differs: {path}")
                        values = {key: clip[key] for key in FIELDS}

                new_groups[dataset].add(first["group"])
                by_source[dataset].update(sources=1)
                if source not in original_sources:
                    by_source[dataset].update(new_sources=1)
                for _, row, cuts in entries:
                    for start, end in zip(cuts[:-1], cuts[1:], strict=True):
                        length = end - start
                        last = cursor + length
                        for key, output_array in arrays.items():
                            section = values[key][start:end]
                            if section.shape != (length, output_array.shape[1]) or not np.isfinite(section).all():
                                raise ValueError(f"Invalid {key} for {source}@{start}-{end}")
                            output_array[cursor:last] = section
                        name = f"{source}@{start}-{end}"
                        index = len(windows)
                        write_line(ref, {"index": index, "start": 0, "end": length})
                        write_line(moves, row | {
                            "clip_id": name, "index": index, "fps": FPS,
                            "source_50hz_frame_range": [start, end],
                            "start": cursor, "end": last, "frames": length,
                        })
                        by_source[dataset].update(windows=1, frames=length)
                        by_direction[row["direction"]].update(windows=1, frames=length)
                        windows.append(name)
                        ends.append(last)
                        cursor = last

        for key, array in arrays.items():
            array.flush()
            if not np.array_equal(array[:source_frames], source_arrays[key]):
                raise ValueError(f"Original packed samples changed: {key}")
        if cursor != total:
            raise ValueError("The written frame count differs from the plan")
        for dataset, groups in new_groups.items():
            by_source[dataset]["recording_groups"] = len(groups)
        np.save(pack / "motion_ends.npy", np.array(ends, dtype=source_ends.dtype))
        shutil.copyfile(base / "joint_names.json", pack / "joint_names.json")
        shutil.copyfile(base / "fps.npy", pack / "fps.npy")
        (pack / "motion_names.json").write_text(json.dumps(windows))
        shutil.copyfile(additions, staged / "selected-intervals.json")
        summary = {
            "fps": FPS, "original_windows": len(source_names), "original_frames": source_frames,
            "added_windows": len(windows) - len(source_names), "added_frames": total - source_frames,
            "total_windows": len(windows), "total_frames": total, "by_dataset": by_source,
            "by_direction": by_direction,
        }
        (staged / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
        staged.rename(output)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "reference", "external", "holdout", "additions", "output"):
        parser.add_argument(name, type=Path)
    build(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
