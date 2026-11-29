"""Prepare separate FS3 run inputs and verify the published training arrays."""

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
from time import perf_counter

from data_tools.fs2_motions import compare_arrays, load_prepared, records
from training.p4_config import ROOT, put_json

PREPARED = ROOT / "runs/bones-seed-button-actions-20261126-v1/prepared-train"
P9 = ROOT / "runs/bones-full-20261126-fs2-v1/data/p9"
RELEASE = ROOT / "data/processed/bones_seed/2f59b2077b9da34dd4e43618e705c7cb962c9a66/50hz-full-v3"


def copy_configuration(source, destination):
    destination.mkdir()
    for name in ("motions.jsonl", "motions.txt", "pack.json", "config.json"):
        shutil.copyfile(source / name, destination / name)
    (destination / "packed").symlink_to(source / "packed", target_is_directory=True)


def check_release(run):
    started = perf_counter()
    ready = json.loads((RELEASE / "READY.json").read_text())
    cfg, inputs = load_prepared(PREPARED)
    clips = inputs["clips"]
    extent = (len(clips), clips[-1]["end"])
    assert ready["version"] == RELEASE.name and ready["loaded_training_arrays_match_pack"] is True
    assert ROOT / ready["prepared_training_data"] == PREPARED
    assert extent == (ready["training_segments"], ready["training_frames_50hz"]) == (53553, 20840345)
    release = RELEASE / "release"
    listed = (release / "train.txt").read_text().splitlines()
    by_id = {}
    for clip, path, row in zip(clips, listed, records(release / "train.jsonl"), strict=True):
        assert (clip["clip_id"], clip["path"], clip["frames"]) == (
            row["stable_id"], row["output_path"], row["output_frames"]
        )
        assert path == clip["path"]
        by_id[clip["clip_id"]] = clip
    buttons = list(records(release / "button-actions.jsonl"))
    assert len({row["stable_id"] for row in buttons}) == 272
    assert Counter(row["split"] for row in buttons) == {
        "train": 8, "tuning_validation": 92, "independent_test": 172
    }
    button_train = []
    for row in buttons:
        assert (row["stable_id"] in by_id) == (row["split"] == "train")
        if row["split"] == "train":
            button_train.append(row)
            clip = by_id[row["stable_id"]]
            assert (clip["path"], clip["frames"]) == (row["output_path"], row["output_frames"])
    compare_arrays(PREPARED / "packed", clips, inputs["joint_names"])
    put_json(run / "release-verification.json", {
        "release": str(RELEASE), "prepared": str(PREPARED), "clips": extent[0],
        "frames": extent[1], "fps": 50, "motion_ends_type": "int64",
        "joint_names": inputs["joint_names"], "all_six_reference_arrays_match": True,
        "button_counts": dict(Counter(row["split"] for row in buttons)),
        "button_train": button_train, "elapsed_s": perf_counter() - started,
    })
    for source, label in ((P9, "p9-paired"), (PREPARED, "v3-paired")):
        destination = run / "data" / label
        copy_configuration(source, destination)
        paired, paired_inputs = load_prepared(destination)
        assert paired_inputs["joint_names"] == inputs["joint_names"]
        paired["episode_length_s"] = cfg["episode_length_s"]
        settings = paired["profiles"]["multi"]
        assert {k: v for k, v in settings.items() if k != "clips"} == {
            k: v for k, v in cfg["profiles"]["multi"].items() if k != "clips"
        }
        assert {k: v for k, v in paired.items() if k != "profiles"} == {
            k: v for k, v in cfg.items() if k != "profiles"
        }
        paired["fs3_collection"] = {"batch_iterations": 64}
        put_json(destination / "config.json", paired)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    check_release(parser.parse_args().run.resolve())
