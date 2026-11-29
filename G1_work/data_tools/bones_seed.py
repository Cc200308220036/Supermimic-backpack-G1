"""Select, extract and convert BONES-SEED's headered G1 CSV clips."""

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import tarfile
import tempfile
from collections import Counter
from pathlib import Path, PurePosixPath

import numpy as np

WORK = Path(__file__).resolve().parents[1]
PROFILE = WORK / "configs/data/bones_seed_g1.json"
CONTRACT = WORK / "configs/robot/g1_backpack_control_contract.json"
ROOT_COLUMNS = [
    "Frame",
    *("root_translate" + axis for axis in "XYZ"),
    *("root_rotate" + axis for axis in "XYZ"),
]
CATEGORIES = ("forward_walk", "stand", "stop", "turn")
EXCLUDED = re.compile(
    r"\b(chair|bench|stairs?|ladder|slope|staircase|wall|obstacle|dog|leash|stoop\w*|crawl\w*|jump\w*|run\w*|jog\w*|box|dance|sitting|squat\w*|crouch\w*)\b"
)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def put_json(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        pending = Path(temp) / path.name
        pending.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
        os.replace(pending, path)


def joint_names():
    return [entry["joint_name"] for entry in json.loads(CONTRACT.read_text())["joints"]]


def motion_path(value):
    path = PurePosixPath(value)
    if path.parts[:1] == ("csv",):
        path = PurePosixPath("g1") / path
    if (
        path.is_absolute()
        or ".." in path.parts
        or path.parts[:2] != ("g1", "csv")
        or path.suffix.lower() != ".csv"
    ):
        raise ValueError(f"Unexpected G1 archive member: {value!r}")
    return path.as_posix()


def classify(row):
    name = re.sub(
        r"[^a-z0-9]+", " ", (row["content_name"] + " " + row["filename"]).lower()
    )
    style = row["content_uniform_style"].strip().lower()
    props = row["content_props"].strip().lower()
    if style not in {"neutral", ""} or props not in {
        "",
        "0",
        "no",
        "false",
        "none",
        "nan",
        "no props",
    }:
        return None
    if row["is_mirror"].strip().lower() not in {"false", "0", "0.0"} or EXCLUDED.search(
        name
    ):
        return None
    if re.search(r"\b(stop\w*|decelerat\w*|halt\w*)\b", name):
        return "stop" if "walk" in name else None
    if re.search(r"\bturn\w*\b", name):
        return "turn" if "walk" in name or "stand" in name else None
    if re.search(r"\b(idle|stand\w*)\b", name) and "walk" not in name:
        return (
            "stand" if not re.search(r"\b(up|down|one|leg|reach\w*)\b", name) else None
        )
    if re.search(r"\bwalk\w*\b", name) and not re.search(
        r"\b(back\w*|side\w*|lateral|left|right|diagonal\w*|zigzag|pivot\w*|circle\w*)\b",
        name,
    ):
        return "forward_walk"
    return None


def select_candidates(metadata, output, per_category, source_fps, revision, available):
    candidates = {key: [] for key in CATEGORIES}
    seen_paths = set()
    with metadata.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            category = classify(row)
            frames = int(float(row["move_duration_frames"] or 0))
            if category is None or not 2 * source_fps <= frames <= 14 * source_fps:
                continue
            actor = row["take_actor"].strip() or row.get("actor_uid", "").strip()
            take = row["take_org_name"].strip() or row["take_name"].strip()
            if not actor or not take or not row["move_g1_path"]:
                continue
            path = motion_path(row["move_g1_path"])
            if available is not None and path not in available:
                continue
            if path in seen_paths:
                raise ValueError(f"Duplicate candidate path in metadata: {path}")
            seen_paths.add(path)
            candidates[category].append(
                {
                    "clip_id": row["move_name"],
                    "member": path,
                    "name": row["content_name"] or row["filename"],
                    "category": category,
                    "metadata_frames": frames,
                    "capture_take": take,
                    "source_group": actor,
                    "source_revision": revision,
                }
            )
    selected = []
    counts = {}
    for category, rows in candidates.items():
        counts[category] = len(rows)
        # Prefer 4–6 second clips and sample different performers first.
        rows.sort(
            key=lambda row: (
                abs(row["metadata_frames"] - 5 * source_fps),
                row["member"],
            )
        )
        per_actor = Counter()
        for cap in (1, 2, 4):
            for row in rows:
                group = row["source_group"]
                if per_actor[group] < cap and not row.get("selected"):
                    row["selected"] = True
                    per_actor[group] += 1
                    selected.append(row)
                if sum(per_actor.values()) >= per_category:
                    break
            if sum(per_actor.values()) >= per_category:
                break
    for row in selected:
        row.pop("selected")
    put_json(
        output,
        {
            "revision": revision,
            "metadata_sha256": digest(metadata),
            "eligible": counts,
            "clips": selected,
        },
    )
    print(
        "Eligible:",
        counts,
        "selected:",
        dict(Counter(row["category"] for row in selected)),
    )


def extract_selected(archive, members, raw_dir):
    remaining = set(members)
    existing = {name for name in remaining if (raw_dir / name).is_file()}
    remaining -= existing
    if remaining:
        with tarfile.open(archive, "r|gz", bufsize=1024**2) as tar:
            for entry in tar:
                name = PurePosixPath(entry.name).as_posix()
                if name.startswith("csv/"):
                    name = "g1/" + name
                if name not in remaining:
                    continue
                if not entry.isfile() or entry.size > 64 * 1024**2:
                    raise ValueError(
                        f"Unsafe or unexpectedly large CSV member: {entry.name}"
                    )
                relative = motion_path(name)
                output = raw_dir / relative
                output.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(dir=output.parent) as temp:
                    pending = Path(temp) / output.name
                    with tar.extractfile(entry) as source, pending.open("wb") as dest:
                        shutil.copyfileobj(source, dest)
                    if pending.stat().st_size != entry.size:
                        raise ValueError(f"Truncated CSV: {name}")
                    try:
                        os.link(pending, output)
                    except FileExistsError:
                        if digest(pending) != digest(output):
                            raise
                remaining.remove(name)
                if not remaining:
                    break
    if remaining:
        raise ValueError(f"Missing archive members: {sorted(remaining)}")
    print(f"CSV inputs available: {len(members)} ({len(existing)} already extracted)")


def multiply(a, b):
    aw, av = a[..., :1], a[..., 1:]
    bw, bv = b[..., :1], b[..., 1:]
    return np.concatenate(
        (
            aw * bw - (av * bv).sum(axis=-1, keepdims=True),
            aw * bv + bw * av + np.cross(av, bv),
        ),
        axis=-1,
    )


def unit_continuous(q):
    norms = np.linalg.norm(q, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms < 1e-12):
        raise ValueError("Invalid quaternion norm")
    q = q / norms
    sign = np.where((q[1:] * q[:-1]).sum(axis=1) < 0, -1.0, 1.0)
    return q * np.r_[1.0, np.cumprod(sign)][:, None]


def euler_xyz(degrees):
    x, y, z = (np.deg2rad(degrees) * 0.5).T
    cx, cy, cz = np.cos(x), np.cos(y), np.cos(z)
    sx, sy, sz = np.sin(x), np.sin(y), np.sin(z)
    return unit_continuous(
        np.column_stack(
            (
                cx * cy * cz + sx * sy * sz,
                sx * cy * cz - cx * sy * sz,
                cx * sy * cz + sx * cy * sz,
                cx * cy * sz - sx * sy * cz,
            )
        )
    )


def interpolate_quat(a, b, w):
    dot = np.clip((a * b).sum(axis=1), 0.0, 1.0)
    angle = np.arccos(dot)[:, None]
    denom = np.sinc(angle / np.pi)
    return unit_continuous(
        a * ((1.0 - w) * np.sinc((1.0 - w) * angle / np.pi) / denom)
        + b * (w * np.sinc(w * angle / np.pi) / denom)
    )


def angular_velocity(q, fps):
    relative = multiply(q[1:], q[:-1] * [1.0, -1.0, -1.0, -1.0])
    xyz = relative[:, 1:]
    norm = np.linalg.norm(xyz, axis=1, keepdims=True)
    half_angle = np.arctan2(norm, np.maximum(relative[:, :1], 0.0))
    interval = (2 * fps / np.sinc(half_angle / np.pi)) * xyz
    return np.vstack((interval[0], (interval[:-1] + interval[1:]) / 2, interval[-1]))


def read_clip(path, names):
    expected = [*ROOT_COLUMNS, *(name + "_dof" for name in names)]
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.reader(stream)
        header = [name.strip() for name in next(reader, [])]
        if len(set(header)) != 36 or set(header) != set(expected) or len(header) != 36:
            raise ValueError(
                f"Expected 36 unique named CSV columns; missing={sorted(set(expected) - set(header))}, extra={sorted(set(header) - set(expected))}"
            )
        rows = []
        for i, row in enumerate(reader, 2):
            if len(row) != len(header):
                raise ValueError(f"CSV line {i} contains {len(row)} columns")
            rows.append([float(value) for value in row])
    if len(rows) < 2:
        raise ValueError("CSV requires at least two frames")
    values = np.asarray(rows, dtype=np.float64)[
        :, [header.index(name) for name in expected]
    ]
    frame = values[:, 0]
    if not np.isfinite(values).all():
        raise ValueError("CSV contains non-finite values")
    if np.any(frame != np.floor(frame)) or not np.all(np.diff(frame) == 1):
        raise ValueError("Frame indices must be contiguous integers")
    return values, header


def convert_clip(source, names, fps_in, fps_out, metadata_frames):
    data, header = read_clip(source, names)
    count = len(data)
    if metadata_frames is not None and abs(count - metadata_frames) > 2:
        raise ValueError(f"CSV has {count} frames; v004 records {metadata_frames}")
    return resample_clip(data, header, names, fps_in, fps_out)


def resample_clip(data, header, names, fps_in, fps_out):
    count = len(data)
    duration = (count - 1) / fps_in
    target_count = math.floor(duration * fps_out + 1e-9) + 1
    if target_count < 2:
        raise ValueError("Clip has fewer than two frames on the output time grid")
    sample = np.minimum(np.arange(target_count) * fps_in / fps_out, count - 1)
    a = np.floor(sample).astype(int)
    b = np.minimum(a + 1, count - 1)
    blend = (sample - a)[:, None]
    linear = np.column_stack((data[:, 1:4] * 0.01, np.deg2rad(data[:, 7:])))
    interpolated = linear[a] + blend * (linear[b] - linear[a])
    pos, joints = interpolated[:, :3], interpolated[:, 3:]
    input_quat = euler_xyz(data[:, 4:7])
    quat = interpolate_quat(input_quat[a], input_quat[b], blend)
    values = {
        "root_pos_w": pos,
        "root_quat_w": quat,
        "root_lin_vel_w": np.gradient(pos, 1.0 / fps_out, axis=0),
        "root_ang_vel_w": angular_velocity(quat, fps_out),
        "joint_pos": joints,
        "joint_vel": np.gradient(joints, 1.0 / fps_out, axis=0),
    }
    values = {key: value.astype(np.float32) for key, value in values.items()}
    if not all(np.isfinite(value).all() for value in values.values()):
        raise ValueError("Non-finite NPZ values")
    values.update(
        joint_names=np.asarray(names), fps=np.asarray(fps_out, dtype=np.float32)
    )
    report = {
        "input_frames": count,
        "output_frames": target_count,
        "input_duration_s": duration,
        "output_duration_s": (target_count - 1) / fps_out,
        "input_fps": fps_in,
        "output_fps": fps_out,
        "input_header": header,
        "input_frame_index": [int(data[0, 0]), int(data[-1, 0])],
        "joint_names": names,
        "max_quaternion_norm_error": float(
            np.max(np.abs(np.linalg.norm(values["root_quat_w"], axis=1) - 1))
        ),
        "peak_root_linear_speed_m_s": float(
            np.linalg.norm(values["root_lin_vel_w"], axis=1).max()
        ),
        "peak_root_angular_speed_rad_s": float(
            np.linalg.norm(values["root_ang_vel_w"], axis=1).max()
        ),
        "peak_joint_speed_rad_s": float(np.abs(values["joint_vel"]).max()),
    }
    return values, report


def publish_clip(candidate, source, output_dir, profile, fps_in, names):
    member = motion_path(candidate["member"])
    clip_dir = output_dir / Path(member).relative_to("g1/csv").with_suffix("")
    clip_dir.parent.mkdir(parents=True, exist_ok=True)
    record = {
        **candidate,
        "source_sha256": digest(source),
        "conversion_version": profile["conversion_version"],
        "converter_sha256": digest(Path(__file__)),
        "control_contract_sha256": digest(CONTRACT),
    }
    fps_out = profile["target_fps"]
    npz_file = clip_dir / "motion.npz"
    if not clip_dir.exists():
        values, details = convert_clip(
            source, names, fps_in, fps_out, candidate.get("metadata_frames")
        )
        with tempfile.TemporaryDirectory(dir=clip_dir.parent) as temp:
            pending = Path(temp) / "clip"
            pending.mkdir()
            np.savez_compressed(pending / "motion.npz", **values)
            data = {**record, **details, "npz_sha256": digest(pending / "motion.npz")}
            put_json(pending / "conversion.json", data)
            try:
                pending.rename(clip_dir)
            except OSError:
                if not clip_dir.is_dir():
                    raise
    previous = json.loads((clip_dir / "conversion.json").read_bytes())
    if (
        any(previous.get(key) != value for key, value in record.items())
        or previous.get("input_fps") != fps_in
        or previous.get("output_fps") != fps_out
        or previous.get("npz_sha256") != digest(npz_file)
    ):
        raise ValueError(
            f"Existing output differs from the source, settings or recorded checksum: {clip_dir}"
        )
    return {
        **previous,
        "status": "converted",
        "npz": npz_file.relative_to(output_dir).as_posix(),
    }


def main():
    profile = json.loads(PROFILE.read_bytes())
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    select = sub.add_parser("select")
    select.add_argument("metadata", type=Path)
    select.add_argument("output", type=Path)
    select.add_argument("--per-category", type=int, default=12)
    select.add_argument(
        "--available-members",
        type=Path,
        help="Optional newline-separated inventory of fully readable CSV members.",
    )
    extract = sub.add_parser("extract")
    extract.add_argument("archive", type=Path)
    extract.add_argument("candidates", type=Path)
    extract.add_argument("raw_dir", type=Path)
    convert = sub.add_parser("convert")
    convert.add_argument("candidates", type=Path)
    convert.add_argument("raw_dir", type=Path)
    convert.add_argument("output_dir", type=Path)
    convert.add_argument("report", type=Path)
    convert.add_argument("--input-fps", type=float, required=True)
    convert.add_argument(
        "--member", action="append", help="Convert only the named candidate(s)."
    )
    args = parser.parse_args()
    if args.command == "select":
        if args.per_category < 1:
            parser.error("--per-category must be positive")
        available = None
        if args.available_members is not None:
            available = {
                motion_path(line)
                for line in args.available_members.read_text().splitlines()
                if line.strip()
            }
        select_candidates(
            args.metadata,
            args.output,
            args.per_category,
            profile["source_fps"],
            profile["revision"],
            available,
        )
        return 0
    candidates = json.loads(args.candidates.read_bytes())
    if candidates["revision"] != profile["revision"]:
        parser.error("Candidate and profile revision differ")
    rows = {motion_path(row["member"]): row for row in candidates["clips"]}
    if len(rows) != len(candidates["clips"]) or not rows:
        parser.error("Candidate manifest is empty or contains duplicate paths")
    if args.command == "extract":
        extract_selected(args.archive, set(rows), args.raw_dir)
        return 0
    if not math.isfinite(args.input_fps) or args.input_fps <= 0:
        parser.error("--input-fps must be finite and positive")
    chosen = list(dict.fromkeys(args.member)) if args.member else list(rows)
    if set(chosen) - rows.keys():
        parser.error("Unknown --member in candidate manifest")
    names = joint_names()
    results = []
    for member in chosen:
        row = rows[member]
        try:
            result = publish_clip(
                row,
                args.raw_dir / member,
                args.output_dir,
                profile,
                args.input_fps,
                names,
            )
        except (OSError, ValueError) as error:
            result = {**row, "status": "rejected", "reason": str(error)}
        results.append(result)
    put_json(args.report, {"revision": profile["revision"], "clips": results})
    failures = sum(row["status"] == "rejected" for row in results)
    print(
        f"Converted {len(results) - failures}; rejected {failures}. Report: {args.report}"
    )
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
