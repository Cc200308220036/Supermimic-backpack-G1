"""比较本次十份权重和续训起点在相同速度输入下的表现。"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
PRIOR = OUT.parents[1] / "navigation-comparison/evaluation-20261203"
sys.path.insert(0, str(PRIOR))
import evaluate_controls as controls
from evaluation.official_velocity_checkpoints import write_report

GEARS = [0.15, 0.30, 0.50, 0.75, 1.25, 2.0]
CRUISE = [[v, 0, 0] for v in GEARS] + [
    [.5, 0, .6], [.5, 0, -.6], [0, .25, .4], [0, -.25, -.4],
    [0, 0, .6], [0, 0, -.6], [-.3, 0, 0],
]


def paths():
    root, = OUT.parent.glob("logs/*/*/checkpoints")
    files = sorted(root.glob("step-*"))
    assert [int(p.name[5:]) for p in files] == list(range(5000, 50001, 5000))
    parent = Path(json.loads((files[0]/"metadata.json").read_text())["initialize_from"])
    for p in files:
        m = json.loads((p/"metadata.json").read_text())
        assert (m["initial_step"], m["continuation_steps"], Path(m["initialize_from"])) == (155000, int(p.name[5:]), parent)
        assert m["runner"]["history_length"] == 10 and m["runner"]["mixed_navigation"]
        assert m["velocity_coordinates"] == "heading_xy_world_yaw"
    return {"parent": parent, **{p.name:p for p in files}}


def yaw(q):
    w, x, y, z = q.T
    return np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))


@torch.inference_mode()
def cruise_test(sim, actor, representation, goals, headings):
    state = sim.reset()
    target = sim.goal.new_tensor(goals)
    alive = torch.ones(len(goals), dtype=torch.bool, device=target.device)
    data = []
    for i in range(850):
        sim.goal.copy_(target * np.clip((i-49)/50, 0, 1))
        state = sim.advance(actor, representation, state, alive)
        data.append(torch.cat([sim.measured_velocity(state), state[:, :7]], dim=-1))
    frames = torch.stack(data).transpose(0, 1).cpu().numpy()
    cases = []
    for i, (goal, heading, sample, ok) in enumerate(zip(goals, headings, frames, alive.tolist(), strict=True)):
        row = dict(goal=goal.tolist(), heading=int(heading), fell=not ok)
        cases.append(row)
        if not ok:
            continue
        # 末 12 秒全速段；恒速 15 秒开始前的最后一帧作为航向与位置起点。
        v = sample[-600:, :3].astype(float)
        course = np.unwrap(yaw(sample[99:, 6:10]))
        pos = sample[99:, 3:5] - sample[99, 3:5]
        # 相对试验初始朝向的侧偏，保留起步及加速阶段产生的方向偏差。
        initial_yaw = yaw(sim.root[i:i+1, 3:7].cpu().numpy())[0]
        cross = pos @ [-np.sin(initial_yaw), np.cos(initial_yaw)]
        row.update(mean=v.mean(0).tolist(), sd=v.std(0).tolist(),
                   one_second_sd=v.reshape(12,50,3).mean(1).std(0).tolist(),
                   heading_deg=float(np.rad2deg(course[-1]-course[0])),
                   max_heading_deg=float(np.rad2deg(np.abs(course-course[0]).max())),
                   final_cross_m=float(cross[-1]), max_cross_m=float(np.abs(cross).max()))
    return cases


def main(weights=None, output=OUT):
    device = controls.setup_device("cuda:0")
    torch.set_num_threads(1)
    actor, rep, _ = controls.evaluation_actor(controls.STANDING_POSE, controls.DISTILLATION_CHECKPOINTS/"step-080000", device)
    assert actor.history_length == 10
    if weights is None:
        weights = paths()
    grid = controls.command_grid()
    heads = controls.HEADINGS
    gears = np.tile([0., .15, .30, .50, .75], len(heads))
    for mode, commands in (("stops", np.zeros((5,3))), ("cruise", np.array(CRUISE)), ("grid", grid)):
        goals = np.tile(commands,(len(heads),1))
        headings = np.repeat(heads, len(commands))
        sim = controls.SpeedSimulation(controls.STANDING_POSE, goals, headings, device, foot_contacts=(mode=="stops"))
        report = dict(commands=commands.tolist(), headings=list(heads), results={})
        try:
            for name, path in weights.items():
                actor.load_state_dict(controls.load_actor(path/"actor.pt"), strict=True)
                if mode == "grid":
                    value = sim.step_test(actor, rep, commands)
                elif mode == "stops":
                    value = controls.keyboard_test(sim, actor, rep, gears, headings)
                else:
                    value = cruise_test(sim, actor, rep, goals, headings)
                report["results"][name] = value
                write_report(output/(mode+".json"), report)
                print(mode, name, flush=True)
        finally:
            sim.env.close()


if __name__ == "__main__":
    main()
