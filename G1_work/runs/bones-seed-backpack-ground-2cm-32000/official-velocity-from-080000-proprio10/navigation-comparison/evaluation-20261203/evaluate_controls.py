"""在四个起始朝向复测速度指令和低速走停，复用同项目的评估条件。"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
WORK = next(p for p in OUT.parents if p.name == "G1_work")
sys.path.insert(0, str(WORK))
from deploy.play_official_comparison import (
    CONTINUOUS_REFERENCE, DISTILLATION_CHECKPOINTS, STANDING_POSE, use_official_sources,
)
use_official_sources()
from evaluation.official_velocity_checkpoints import (
    HEADINGS, SpeedSimulation, command_grid, evaluation_actor, keyboard_test, load_actor, write_report,
)
from supermimic.scripts.train_utils import setup_device

GROUPS = ("navigation-control", "navigation-matched")


def checkpoints():
    paths = {"起始权重": CONTINUOUS_REFERENCE[1]}
    for group in GROUPS:
        for step in (5000, 10000):
            path, = (OUT.parent / group).glob(f"logs/*/*/checkpoints/step-{step:06}")
            meta = json.loads((path / "metadata.json").read_text())
            assert Path(meta["initialize_from"]) == CONTINUOUS_REFERENCE[1]
            assert meta["continuation_steps"] == step
            paths[f"{group}/{step}"] = path
    return paths


def main():
    device = setup_device("cuda:0")
    torch.set_num_threads(1)
    actor, representation, _ = evaluation_actor(STANDING_POSE, DISTILLATION_CHECKPOINTS / "step-080000", device)
    assert actor.history_length == 10
    commands = command_grid()
    gears = np.tile([0., .15, .30, .50, .75], len(HEADINGS))
    results = {"headings_deg": HEADINGS, "commands": commands.tolist(), "grid": {}, "stopping": {}}
    for mode in ("grid", "stopping"):
        grid = mode == "grid"
        goals = np.tile(commands, (len(HEADINGS), 1)) if grid else np.zeros((len(gears), 3))
        headings = np.repeat(HEADINGS, len(goals) // len(HEADINGS))
        sim = SpeedSimulation(STANDING_POSE, goals, headings, device, foot_contacts=not grid)
        try:
            for label, path in checkpoints().items():
                actor.load_state_dict(load_actor(path / "actor.pt"))
                if grid:
                    result = sim.step_test(actor, representation, commands)
                else:
                    result = keyboard_test(sim, actor, representation, gears, headings)
                results[mode][label] = result
                write_report(OUT / "controls.json", results)
                print(label, mode, result["fell_trials"], result.get("median_relative_error"),
                      result.get("successful_stops"), flush=True)
        finally:
            sim.env.close()


if __name__ == "__main__":
    main()
