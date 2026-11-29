import json
import os
from pathlib import Path

from data_tools.fs2_motions import ordered_inputs, records, write_ordered
from training.fs3_data import PREPARED, RELEASE
from training.p4_config import put_json

run = Path(os.environ["RUN"]).resolve()
release = RELEASE / "release"
rows = list(records(release / "button-actions.jsonl"))
donors = {"A480", "A486"}
original = [r for r in rows if r["split"] == "train"]
added = [
    r for r in rows
    if r["split"] == "tuning_validation" and r["actor_uid"] in donors
]
groups = {r["component_id"] for r in added}
takes = {tuple(r["original_take_key"]) for r in added}
added_ids = {r["stable_id"] for r in added}

def affected(row):
    return (
        row["actor_uid"] in donors
        or row["component_id"] in groups
        or tuple(row["original_take_key"]) in takes
    )

for split in ("train", "independent_test", "historical_validation"):
    assert not any(affected(r) for r in records(release / f"{split}.jsonl"))

tuning = [r for r in rows if r["split"] == "tuning_validation" and not affected(r)]
independent = [r for r in rows if r["split"] == "independent_test"]
parked = [
    r for r in records(release / "tuning_validation.jsonl")
    if affected(r) and r["stable_id"] not in added_ids
]
long_tuning = json.loads((release / "tuning_validation_natural_long_walk.json").read_text())
assert len(long_tuning["clips"]) == 20
assert not any(affected(r) for r in long_tuning["clips"])
assert (len(original), len(added), len(tuning), len(independent), len(parked)) == (8, 64, 28, 172, 13)
assert len(takes) == 32
assert sum(r["output_frames"] for r in added) == 12_594

training = original + [r | {"split": "train"} for r in added]
for name, entries in (
    ("tuning-buttons.jsonl", tuning),
    ("parked.jsonl", parked),
):
    with (run / name).open("x") as stream:
        for row in entries:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")

base = ordered_inputs(PREPARED)
extra = [
    {
        "clip_id": r["stable_id"], "path": r["output_path"],
        "frames": r["output_frames"], "fps": 50,
        "category": r["category"], "actor_uid": r["actor_uid"],
    }
    for r in added
]
cfg = json.loads((PREPARED / "config.json").read_text())
assert write_ordered(run / "data/B", cfg, base + extra) == 20_852_939
assert ordered_inputs(run / "data/B")[:len(base)] == base
cfg["profiles"]["multi"].update(
    max_iterations=8192, save_interval=2048, log_interval=128
)
cfg["fs3_collection"] = {
    "batch_iterations": 64,
    "frame_schedule": {
        "seed": 42, "minimum_iterations": 8192, "button_slots": 64,
        "button_clip_ids": [r["stable_id"] for r in training],
    },
}
put_json(run / "data/B/config.json", cfg)
put_json(run / "button-training-B.json", {"button_train": training})

def pick(entries, actor, family):
    row, = [r for r in entries if r["actor_uid"] == actor
            and r["action_family"] == family and not r["is_mirror"]]
    return row

families = ("high_button_under_push", "mid_button_push", "low_button_under_push")
walk_stop = "street_waiting_at_crossroad_button_press_sequence"
put_json(run / "video-training-episodes.json", {
    "seed": 42, "clips": [pick(training, "A486", family) for family in families]
    + [pick(training, "A423", walk_stop)],
})
put_json(run / "video-independent-episodes.json", {
    "seed": 42, "clips": [pick(independent, "A484", family) for family in families]
    + [pick(independent, "A425", walk_stop)],
})
