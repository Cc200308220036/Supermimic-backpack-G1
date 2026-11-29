"""Select ordered FS2 training motions and write a packed MotionLoader directory."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from contextlib import ExitStack
import json
import os
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from data_tools.bones_seed import joint_names, put_json
from data_tools.fs1_screen import WIDTHS
from training.p4_config import REVISION, ROOT

RELEASE = ROOT / "data/processed/bones_seed" / REVISION / "50hz-full-v1"
RELEASE_VERIFICATION = ROOT / "runs/bones-full-20261125-fs1-v1/publication_verification.json"
P9_CONFIG = ROOT / "configs/train/p9_data_only.json"
DURATION_EDGES = (0, 2, 5, 10, 20, 30, 60, 120)
SEED = 42
CACHE_RELEASE_BYTES = 64 * 2**20


def require(condition, message):
    if not condition:
        raise ValueError(message)


def records(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def read_json(path):
    return json.loads(path.read_text())


def write_ordered(directory, config, rows):
    directory.mkdir(parents=True, exist_ok=False)
    cursor = 0
    with (directory / "motions.jsonl").open("x") as index, (directory / "motions.txt").open("x") as paths:
        for local_index, row in enumerate(rows):
            end = cursor + row["frames"]
            index.write(json.dumps(row | {"index": local_index, "start": cursor, "end": end}) + "\n")
            paths.write(row["path"] + "\n")
            cursor = end
    config["profiles"]["multi"]["clips"] = len(rows)
    config["episode_length_s"] = (max(row["frames"] for row in rows) + 50) / 50
    put_json(directory / "config.json", config)
    return cursor


def capacity_config():
    config = read_json(P9_CONFIG)
    # Physical, learner, reset and network settings carry over from P9.
    config["profiles"]["multi"].update(max_iterations=64, save_interval=64, log_interval=16)
    return config


def p9_rows():
    cfg = read_json(P9_CONFIG)
    manifest = read_json(ROOT / cfg["data_manifest"])
    paths = (ROOT / cfg["training_list"]).read_text().splitlines()
    ordered = [str(Path(manifest["npz_root"]) / name) for name in manifest["train"]]
    require(paths == ordered and len(set(paths)) == 59, "P9 ordered training list differs")
    require(manifest["revision"] == REVISION and manifest["target_fps"] == 50
            and manifest["joint_names"] == joint_names(), "P9 motion metadata differs")
    by_npz = {row["npz"]: row for row in manifest["clips"] if row.get("npz")}
    rows = []
    for i, (name, path) in enumerate(zip(manifest["train"], paths, strict=True)):
        row = by_npz[name]
        rows.append(dict(clip_id=row["clip_id"], path=path, frames=row["frames"], fps=50,
                         source_index=i, actor_uid=row["source_group"], category=row.get("category")))
    require(sum(row["frames"] for row in rows) == 17738, "P9 training frame count differs")
    return rows


def fs1_rows():
    start = perf_counter()
    ready = RELEASE / "READY.json"
    require(ready.read_bytes() == RELEASE_VERIFICATION.read_bytes()
            and read_json(ready)["release_fs2"] is True, "FS1 verification differs from READY")
    release = RELEASE / "release"
    paths = (release / "train.txt").read_text().splitlines()
    training = list(records(release / "train.jsonl"))
    require(paths == [row["output_path"] for row in training] and len(set(paths)) == 53545,
            "FS1 training path count or order differs")
    require(len({row["stable_id"] for row in training}) == len(training)
            and sum(row["output_frames"] for row in training) == 20835401,
            "FS1 stable IDs or frame count differ")
    by_id = {}
    compared = ("output_frames", "output_path", "member_path", "actor_uid", "component_id",
                "output_span_s", "source_span_s")
    for row in records(release / "eligible.jsonl"):
        if row["split"] == "train":
            key = row["stable_id"]
            require(key not in by_id, f"Duplicate training stable ID: {key}")
            by_id[key] = row
    require(len(by_id) == len(training), "FS1 eligible training count differs")
    rows = []
    for index, row in enumerate(training):
        key = row["stable_id"]
        meta = by_id.pop(key)
        require(all(row[k] == meta[k] for k in compared) and meta["target_hz"] == 50
                and key == f"{REVISION}:{row['member_path']}"
                and (ROOT / row["output_path"]).resolve().is_relative_to(RELEASE),
                f"FS1 training metadata differs: {key}")
        walk = meta.get("walking_evidence") or {}
        seconds = row["output_span_s"]
        rows.append(dict(
            clip_id=key, path=row["output_path"], frames=row["output_frames"], fps=50,
            source_index=index, actor_uid=row["actor_uid"], category=meta["category"],
            duration_stratum_lower_s=DURATION_EDGES[bisect_right(DURATION_EDGES, seconds) - 1],
            output_span_s=seconds, walking_speed_band=walk.get("speed_band"),
            walking_median_planar_speed_m_s=walk.get("walking_median_planar_speed_m_s"),
            walking_transitions=sorted(walk["transitions"]) if "transitions" in walk else None,
        ))
    return rows, perf_counter() - start


def nested_samples(rows):
    strata = defaultdict(list)
    for row in rows:
        strata[row["category"], row["duration_stratum_lower_s"]].append(row["source_index"])
    rng = random.Random(SEED)
    choices = []
    for key, indices in sorted(strata.items()):
        rng.shuffle(indices)
        choices.extend((0.0 if i == 0 else (i + 0.5) / len(indices), idx)
                       for i, idx in enumerate(indices))
    choices.sort()
    return [[rows[i] for i in sorted(idx for _, idx in choices[:count])]
            for count in (1000, 10000)]


def coverage(rows):
    known = [row for row in rows if row["walking_transitions"] is not None]
    speeds = [row["walking_speed_band"] for row in rows if row["walking_speed_band"] is not None]
    strata = Counter((row["category"], row["duration_stratum_lower_s"]) for row in rows)
    return dict(
        clips=len(rows), frames=sum(row["frames"] for row in rows),
        longest_frames=max(row["frames"] for row in rows),
        shortest_frames=min(row["frames"] for row in rows),
        actor_count=len({row["actor_uid"] for row in rows if row["actor_uid"]}),
        actor_unknown=sum(not row["actor_uid"] for row in rows),
        clips_by_actor=Counter(row["actor_uid"] for row in rows),
        clips_by_stratum=[dict(category=category, duration_stratum_lower_s=seconds, clips=count)
                          for (category, seconds), count in sorted(strata.items())],
        known_walk_speed_bands=Counter(str(speed) for speed in speeds),
        unknown_walking_speed=len(rows) - len(speeds),
        known_walking_transitions=Counter(name for row in known for name in row["walking_transitions"]),
        walking_review_without_transitions=sum(not row["walking_transitions"] for row in known),
        unknown_walking_transitions=len(rows) - len(known),
    )


def make_lists(output):
    start = perf_counter()
    rows, check_s = fs1_rows()
    small, medium = nested_samples(rows)
    require({row["clip_id"] for row in small} <= {row["clip_id"] for row in medium},
            "Capacity samples are not nested")
    for name, sample in (("1000", small), ("10000", medium), ("full", rows)):
        directory = output / name
        write_ordered(directory, capacity_config(), sample)
        put_json(directory / "coverage.json", coverage(sample))

    shortest = min(rows, key=lambda row: row["frames"])
    next_shortest = min((row for row in rows if row != shortest), key=lambda row: row["frames"])
    pair = sorted([shortest, next_shortest], key=lambda row: row["source_index"])
    trimmed = shortest | {"clip_id": shortest["clip_id"] + ":directed-first-two-frames",
                          "frames": 2, "source_frame_offset": 0,
                          "output_span_s": 0.02}
    write_ordered(output / "directed", capacity_config(), [*pair, trimmed])
    put_json(output / "selection.json", {
        "source": str(RELEASE / "release/train.jsonl"), "seed": SEED,
        "duration_edges_s": DURATION_EDGES,
        "rule": "Group by published category and 50 Hz first-to-last span. Shuffle each group with "
                "Python Random in sorted group order. Rank its first clip at zero and each remaining "
                "zero-based rank i at (i+0.5)/group_size. Break ties by original release index. "
                "Select prefixes of the combined rank and restore release order for loading.",
        "walking_source": "FS1 verified walking intervals only. Unknown fields are recorded explicitly.",
        "fs1_check_s": check_s, "selection_and_write_s": perf_counter() - start - check_s,
    })


def ordered_inputs(directory):
    clips = list(records(directory / "motions.jsonl"))
    paths = (directory / "motions.txt").read_text().splitlines()
    require(clips and paths == [clip["path"] for clip in clips], "Motion paths differ from index")
    require(len({clip["clip_id"] for clip in clips}) == len(clips), "Duplicate motion ID")
    cursor = 0
    for i, clip in enumerate(clips):
        require(clip["index"] == i and clip["start"] == cursor and clip["frames"] >= 2
                and clip["end"] == cursor + clip["frames"] and clip["fps"] == 50,
                f"Invalid clip index: {clip['clip_id']}")
        cursor = clip["end"]
    return clips


def clip_arrays(clip, names):
    path = (ROOT / clip["path"]).resolve(strict=True)
    with path.open("rb") as stream:
        with np.load(stream, allow_pickle=False) as source:
            require(source["joint_names"].tolist() == names and source["fps"].item() == 50,
                    f"Reference rate or joint order differs: {path}")
            arrays = {key: source[key] for key in WIDTHS}
        os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    start = clip.get("source_frame_offset")
    for name, width in WIDTHS.items():
        arr = arrays[name]
        if start is not None:
            arr = arr[start:start + clip["frames"]]
            arrays[name] = arr
        require(arr.shape == (clip["frames"], width) and arr.dtype == np.float32
                and np.isfinite(arr).all(), f"Invalid {name}: {path}")
    return arrays


def verify_pack_headers(pack, clips, names):
    ends = np.load(pack / "motion_ends.npy", allow_pickle=False)
    require(ends.dtype == np.int64 and ends.tolist() == [clip["end"] for clip in clips],
            "Unexpected exclusive clip ends")
    require(read_json(pack / "motion_names.json") == [clip["clip_id"] for clip in clips]
            and read_json(pack / "joint_names.json") == names
            and np.load(pack / "fps.npy", allow_pickle=False).item() == 50,
            "Unexpected packed motion metadata")
    for key, width in WIDTHS.items():
        array = np.load(pack / f"{key}.npy", mmap_mode="r", allow_pickle=False)
        require(array.dtype == np.float32 and array.shape == (int(ends[-1]), width),
                f"Unexpected packed array: {key}")


def release_pages(stream, consumed, *, written=False):
    end = stream.tell()
    # DONTNEED operates on complete pages. Retain the current partial page.
    end_aligned = end - end % os.sysconf("SC_PAGE_SIZE")
    if end_aligned > consumed:
        if written:
            os.fdatasync(stream.fileno())
        os.posix_fadvise(stream.fileno(), consumed, end_aligned - consumed, os.POSIX_FADV_DONTNEED)
    return end_aligned


def write_arrays(pending, clips, names, frames):
    with ExitStack() as stack:
        files = {}
        for name, width in WIDTHS.items():
            stream = stack.enter_context((pending / f"{name}.npy").open("xb", buffering=0))
            np.lib.format.write_array_header_1_0(stream, {
                "descr": np.lib.format.dtype_to_descr(np.dtype(np.float32)),
                "fortran_order": False, "shape": (frames, width),
            })
            os.posix_fallocate(stream.fileno(), stream.tell(), frames * width * 4)
            files[name] = stream
        released = dict.fromkeys(files, 0)
        for clip in clips:
            for name, source in clip_arrays(clip, names).items():
                stream = files[name]
                source.tofile(stream)
                if stream.tell() - released[name] >= CACHE_RELEASE_BYTES:
                    released[name] = release_pages(stream, released[name], written=True)
        for name, stream in files.items():
            os.fdatasync(stream.fileno())
            os.posix_fadvise(stream.fileno(), released[name], 0, os.POSIX_FADV_DONTNEED)


def compare_arrays(pack, clips, names):
    verify_pack_headers(pack, clips, names)
    with ExitStack() as stack:
        files = {}
        for name in WIDTHS:
            stream = stack.enter_context((pack / f"{name}.npy").open("rb", buffering=0))
            require(np.lib.format.read_magic(stream) == (1, 0), f"Unexpected array header: {name}")
            np.lib.format.read_array_header_1_0(stream)
            os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_SEQUENTIAL)
            files[name] = stream
        released = dict.fromkeys(files, 0)
        for clip in clips:
            for name, source in clip_arrays(clip, names).items():
                stream = files[name]
                saved = np.fromfile(stream, dtype=np.float32, count=source.size).reshape(source.shape)
                np.testing.assert_array_equal(saved, source, err_msg=f"Packed content differs: {clip['clip_id']} {name}")
                if stream.tell() - released[name] >= CACHE_RELEASE_BYTES:
                    released[name] = release_pages(stream, released[name])
        for name, stream in files.items():
            require(not stream.read(1), f"Trailing packed array data: {name}")
            os.posix_fadvise(stream.fileno(), released[name], 0, os.POSIX_FADV_DONTNEED)


def pack_motions(directory):
    start = perf_counter()
    clips = ordered_inputs(directory)
    names = joint_names()
    checked_s = perf_counter() - start
    final = directory / "packed"
    pending = directory / "packed.pending"
    require(not final.exists(), f"Pack already exists: {final}")
    pending.mkdir(exist_ok=False)
    frames = clips[-1]["end"]
    start = perf_counter()
    write_arrays(pending, clips, names, frames)
    np.save(pending / "motion_ends.npy", np.asarray([clip["end"] for clip in clips], dtype=np.int64))
    np.save(pending / "fps.npy", np.asarray(50, dtype=np.float32))
    put_json(pending / "joint_names.json", names)
    put_json(pending / "motion_names.json", [clip["clip_id"] for clip in clips])
    write_s = perf_counter() - start
    start = perf_counter()
    compare_arrays(pending, clips, names)
    verify_s = perf_counter() - start
    pending.rename(final)
    put_json(directory / "pack.json", {
        "clips": len(clips), "frames": frames, "fps": 50, "array_widths": WIDTHS,
        "array_bytes": 4 * sum(WIDTHS.values()) * frames,
        "pack_file_bytes": sum(path.stat().st_size for path in final.iterdir()),
        "manifest_check_s": checked_s, "pack_write_s": write_s, "source_compare_s": verify_s,
        "all_source_arrays_reloaded_and_compared": True,
        "write_method": "preallocated sequential arrays with periodic sync and cache release",
        "cache_release_bytes_per_array": CACHE_RELEASE_BYTES,
    })


def load_prepared(directory):
    clips = ordered_inputs(directory)
    names = joint_names()
    pack = directory / "packed"
    pack_report = read_json(directory / "pack.json")
    require(pack_report["clips"] == len(clips) and pack_report["frames"] == clips[-1]["end"]
            and pack_report["all_source_arrays_reloaded_and_compared"] is True,
            "Prepared pack verification differs")
    verify_pack_headers(pack, clips, names)
    cfg = read_json(directory / "config.json")
    require(cfg["profiles"]["multi"]["clips"] == len(clips), "Training clip budget differs")
    return cfg, {
        "clips": clips,
        "joint_names": names,
        "packed_motion": str(pack),
        "ordered_manifest": str(directory / "motions.jsonl"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("p9", "lists", "pack"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    directory = args.directory.resolve()
    require(directory.is_relative_to(ROOT / "runs"), "Output must be inside project runs")
    if args.mode == "p9":
        start = perf_counter()
        write_ordered(directory, capacity_config(), p9_rows())
        put_json(directory / "selection.json", {"manifest_check_and_write_s": perf_counter() - start})
    elif args.mode == "lists":
        make_lists(directory)
    else:
        pack_motions(directory)


if __name__ == "__main__":
    main()
