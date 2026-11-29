"""Publish ordered P9 references from the original subset and screened additions."""

import argparse
import json
from collections import Counter
from pathlib import Path

from data_tools.bones_seed import WORK, put_json


def publish(reviews):
    from data_tools.review_bones import build_reference_model, verify_split

    directory = WORK / "configs/data"
    original = json.loads((directory / "bones_seed_subset_manifest.json").read_text())
    revision = original["revision"]
    root = Path(original["npz_root"]).parent
    expanded_dir = "50hz-p9-v1"
    splits = {
        name: [str(Path(original["npz_root"]).name / Path(path)) for path in original[name]]
        for name in ("train", "validation")
    }
    selected = set(original["train"]) | set(original["validation"])
    rows = [dict(row, npz=str(Path(original["npz_root"]).name / Path(row["npz"])))
            for row in original["clips"] if row.get("npz") in selected]
    old_ids = [row["clip_id"] for row in rows]
    groups = {name: {row["source_group"] for row in rows if row["split"] == name} for name in splits}
    counts = Counter()
    for path in reviews:
        review = json.loads(path.read_text())
        for key in ("revision", "robot_xml_sha256", "thresholds"):
            if review[key] != original[key]:
                raise ValueError(f"The review uses different source settings: {path}: {key}")
        for item in review["clips"]:
            row = {**item, "reference_review_category": item["category"], "category": item["p9_category"]}
            if row.get("npz"):
                row["npz"] = str(Path(expanded_dir) / row["npz"])
            if row["status"] == "screened":
                split = row["planned_split"]
                key = (split, row["category"])
                cap = 4 if split == "train" else 2
                if counts[key] < cap:
                    splits[split].append(row["npz"])
                    groups[split].add(row["source_group"])
                    counts[key] += 1
                    row["split"] = split
                else:
                    row.update(split="reserve", selection_reason="category coverage quota reached")
            row["seconds"] = row["frames"] / original["target_fps"] if "frames" in row else None
            rows.append(row)
    for row in rows[:len(old_ids)]:
        row["seconds"] = row["frames"] / original["target_fps"]
    ids = [row["clip_id"] for row in rows]
    if groups["train"] & groups["validation"] or len(ids) != len(set(ids)):
        raise ValueError("Expanded references have overlapping split performers or duplicate clip IDs")
    categories = {"long_walk", "slow_walk", "fast_walk", "start", "stop", "turn"}
    if any(not counts[(split, category)] for split in splits for category in categories):
        raise ValueError(f"Expanded set lacks screened split/category coverage: {counts}")

    robot = WORK.parent / "g1_backpack_mjlab/xmls/g1.xml"
    _, _, fk = build_reference_model(robot)
    manifest = {key: original[key] for key in (
        "dataset", "revision", "source_files", "source_fps", "target_fps", "joint_names",
        "robot_xml_sha256", "thresholds",
    )}
    manifest.update(dataset_version="bones-seed-g1-50hz-p9-v1", npz_root=str(root), **splits, clips=rows,
                    split_verification={name: verify_split(paths, WORK / root, fk, original["target_fps"])
                                        for name, paths in splits.items()},
                    source_groups={name: sorted(values) for name, values in groups.items()})
    put_json(directory / "bones_seed_p9_manifest.json", manifest)
    for name, paths in splits.items():
        (directory / f"bones_seed_p9_{name}.txt").write_text("".join(f"{root / path}\n" for path in paths))
    spec = {"data_manifest": "configs/data/bones_seed_p9_manifest.json",
            "training_list": "configs/data/bones_seed_p9_train.txt",
            "validation_list": "configs/data/bones_seed_p9_validation.txt"}
    evaluation = WORK / "configs/eval"
    put_json(evaluation / "p9_expanded_set.json", spec)
    indexed = {row["npz"]: row for row in rows if row.get("npz")}
    added = [indexed[clip] for paths in splits.values() for clip in paths if indexed[clip]["clip_id"] not in old_ids]
    put_json(evaluation / "p9_added_set.json", {**spec, "clip_ids": [row["clip_id"] for row in added]})
    long_references = [row["clip_id"] for row in added if row["split"] == "validation" and row["category"] == "long_walk"]
    put_json(evaluation / "p9_long_set.json", {**spec, "clip_ids": long_references[:1]})
    print(manifest["split_verification"], dict(counts), "long episode:", long_references[:1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reviews", nargs="+", type=Path)
    publish(parser.parse_args().reviews)


if __name__ == "__main__":
    main()
