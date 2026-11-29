"""复算 B 组划分、训练配置与输入帧数。"""
from collections import Counter
from itertools import combinations
import json
import os
from pathlib import Path

from data_tools.fs2_motions import load_prepared, records
from training.fs3_data import RELEASE
from training.p4_config import put_json

run = Path(os.environ["RUN"])
release = RELEASE / "release"
old = list(records(release / "train.jsonl"))
buttons = json.loads((run / "button-training-B.json").read_text())["button_train"]
added = [r for r in buttons if r["actor_uid"] in {"A480", "A486"}]
train = old + added
tune = list(records(run / "tuning-buttons.jsonl"))
test = [r for r in records(release / "button-actions.jsonl") if r["split"] == "independent_test"]
long = {s: json.loads((release / f"{s}_natural_long_walk.json").read_text())["clips"]
        for s in ("tuning_validation", "independent_test")}
parked = list(records(run / "parked.jsonl"))
parked_ids = {r["stable_id"] for r in parked + added}
remaining = [r for r in records(release / "tuning_validation.jsonl") if r["stable_id"] not in parked_ids]
splits = {"B": train, "remaining_tuning": remaining, "independent_test": list(records(release / "independent_test.jsonl")),
          "historical_validation": list(records(release / "historical_validation.jsonl"))}
specific = {"B":train, "tuning_buttons":tune, "test_buttons":test,
            "tuning_walk":long["tuning_validation"], "test_walk":long["independent_test"]}
def keys(r, field):
    v = r[field]
    return tuple(v) if isinstance(v, list) else v
def compare(splits, pairs):
    out = {}
    for a,b in pairs:
        pair = {}
        for f in ("actor_uid","component_id","original_take_key"):
            values = {keys(r,f) for r in splits[a]} & {keys(r,f) for r in splits[b]}
            pair[f] = sorted(values)
        out[f"{a} vs {b}"] = pair
    return out
all_overlap = compare(splits, combinations(splits, 2))
focused = compare(specific, [("B",b) for b in specific if b != "B"])
assert all(not v for result in [all_overlap,focused] for pair in result.values() for v in pair.values()), (all_overlap, focused)
cfg, inputs = load_prepared(run/"data/B")
short, _ = load_prepared(run/"data/B-check")
assert [r["stable_id"] for r in train] == [c["clip_id"] for c in inputs["clips"]]
assert all(r["output_frames"]==c["frames"] and r["output_path"]==c["path"] for r,c in zip(train,inputs["clips"],strict=True))
assert (len(train), sum(r["output_frames"] for r in train)) == (53617,20852939)
assert (len(buttons), sum(r["output_frames"] for r in buttons)) == (72,17538)
old_config = json.loads((run.parent/"bones-full-20261126-fs3-frame-v1/formal/checkpoints/iter-043455/configuration.json").read_text())["config"]
def unchanged(cfg):
    general = {k:v for k,v in cfg.items() if k not in {"fs3_collection","profiles"}}
    profile = {k:v for k,v in cfg["profiles"]["multi"].items() if k not in {"clips","max_iterations","save_interval","log_interval"}}
    return general, profile
assert unchanged(short)==unchanged(cfg)==unchanged(old_config)
report = dict(train_clips=len(train), train_frames=sum(r["output_frames"] for r in train), button_clips=len(buttons),
              button_frames=sum(r["output_frames"] for r in buttons), donor_actors=Counter(r["actor_uid"] for r in added),
              donor_frames=sum(r["output_frames"] for r in added), donor_takes=len({tuple(r["original_take_key"]) for r in added}),
              donor_families=Counter("lever" if "_lever_" in r["action_family"] else "button" for r in added),
              splits={k:len(v) for k,v in splits.items()}, eval_clips={k:len(v) for k,v in specific.items() if k != "B"},
              parked_clips=len(parked), all_split_intersections=all_overlap, training_vs_evaluation=focused,
              learning_and_simulation_config_matches_initial=True)
put_json(run / "split-verification.json",report)
print(json.dumps(report))
