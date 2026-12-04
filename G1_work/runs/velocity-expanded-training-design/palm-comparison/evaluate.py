"""对同一站姿和四个朝向比较两种慢走来路、六档直行、走停与组合指令。"""

# 复用项目已有的直行评测入口及其训练包路径。
# ruff: noqa: E402
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT.parent / "training-design.json").read_text())
sys.path.insert(0, str(ROOT.parent / "evaluation"))
from straight import c
from evaluation.official_velocity_checkpoints import stop_delay
from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat
from supermimic.tasks.palm_walk import (
    relative_hands,
    slow_route,
    STAND_ROUTE,
    SLOWDOWN_ROUTE,
)

GEARS = [0.15, 0.30, 0.50, 0.75, 1.25, 2.0, 0.15]
HEADS = c.HEADINGS
OUT = ROOT / "evaluation"


def write(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(
        json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    )
    temp.replace(path)


def selected():
    yield "parent", Path(CFG["initialize_from"])
    for group in ("weight-0", "weight-005"):
        for step in (500, 1000, 1500, 2000):
            name = f"step-{step:06d}"
            while True:
                paths = list(
                    (ROOT / group).glob(
                        "logs/*/*/checkpoints/" + name + "/metadata.json"
                    )
                )
                if paths:
                    break
                time.sleep(12)
            yield group + "-" + name, paths[-1].parent


def count_steps(force, forward):
    prev_pos = [None, None]
    landings = []
    for foot in range(2):
        support = force[:, foot] > 1.0
        for i in range(2, len(support) - 2):
            if support[i - 2 : i].any() or not support[i : i + 2].all():
                continue
            pos = forward[i, foot]
            if (
                prev_pos[foot] is not None
                and i >= len(force) - 500
                and pos - prev_pos[foot] >= 0.02
            ):
                landings.append((i, foot))
            prev_pos[foot] = pos
    counts = [0, 0]
    previous = None
    for _, foot in sorted(landings):
        if previous != foot:
            counts[foot] += 1
            previous = foot
    return counts


@torch.inference_mode()
def routes(sim, actor, representation):
    robot = sim.raw.scene["robot"]
    torso = robot.body_names.index("torso_link")

    def pair(suffix):
        return [
            robot.body_names.index(side + "_" + suffix + "_link")
            for side in ("left", "right")
        ]

    feet, hands = pair("ankle_roll"), pair("wrist_yaw")
    shoulders, elbows = pair("shoulder_yaw"), pair("elbow")
    bank = json.loads((ROOT / "reference.json").read_text())
    dev = sim.goal.device
    center = torch.tensor(bank["center_wxyz"], device=dev)
    radius = torch.tensor(bank["radius_deg"], device=dev)
    standing = torch.tensor(bank["standing_wxyz"], device=dev)
    state = sim.reset()
    n = len(sim.goal)
    gears = torch.tensor(np.tile(GEARS, len(HEADS)), dtype=torch.float32, device=dev)
    periods = torch.tensor(
        np.tile([STAND_ROUTE] * 6 + [SLOWDOWN_ROUTE], len(HEADS)), device=dev
    )
    ticks = torch.arange(SLOWDOWN_ROUTE, device=dev)[:, None].expand(-1, n)
    commands = slow_route(ticks, periods, gears)
    commands = torch.where(ticks < periods, commands, 0.0)
    alive = torch.ones(n, device=dev, dtype=torch.bool)
    traces = []
    for goal in commands:
        sim.goal[:, 0] = goal
        state = sim.advance(actor, representation, state, alive)
        q = state[:, 3:7]
        pos = robot.data.body_link_pos_w
        foot = pos[:, feet]
        lead = quat_apply_inverse(yaw_quat(q), foot[:, 0] - foot[:, 1])[:, 0]
        phase = (lead > 0.03).long() + 2 * (lead < -0.03).long()
        palms = relative_hands(robot.data.body_link_quat_w, torso, hands)

        def angle(other):
            return 2 * torch.acos((palms * other).sum(-1).abs().clamp(max=1)).rad2deg()

        error = angle(center[phase])
        excess = (error - radius[phase]).clamp_min(0)
        bend = (
            torch.nn.functional.cosine_similarity(
                pos[:, elbows] - pos[:, shoulders],
                pos[:, hands] - pos[:, elbows],
                dim=-1,
            )
            .clamp(-1, 1)
            .acos()
            .rad2deg()
        )
        w, x, y, z = q.unbind(-1)
        yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        force = sim.raw.scene["evaluation_feet"].data.force[..., 2].abs()
        traces.append(
            torch.cat(
                (
                    state[:, :2],
                    yaw[:, None],
                    sim.measured_velocity(state),
                    force,
                    foot[:, :, :2].flatten(1),
                    error,
                    excess,
                    angle(standing),
                    bend,
                    alive[:, None],
                ),
                1,
            )
        )
    data = torch.stack(traces, 1).cpu().numpy()
    result = []
    for i, row in enumerate(data):
        k = i % len(GEARS)
        start = 300 if k == 6 else 100
        cruise = row[start : start + 750]
        measure = cruise[150:]
        yaw = row[start - 1, 2]
        along = np.array([np.cos(yaw), np.sin(yaw)])
        # 横向偏移以发令前身体朝向定义，保留起步引入的方向误差。
        y0 = row[0, 2]
        cross = np.array([-np.sin(y0), np.cos(y0)])
        xy = cruise[-1, :2] - row[start - 1, :2]
        advance = cruise[:, 8:12].reshape(-1, 2, 2) @ along
        park = row[start + 800 : start + 950]
        settled = (
            (np.linalg.norm(park[:, 3:5], axis=-1) < 0.05)
            & (abs(park[:, 5]) < 0.1)
            & (park[:, 6:8] > 1).all(1)
        )
        last = start + 949
        result.append(
            dict(
                heading_deg=int(HEADS[i // len(GEARS)]),
                gear=GEARS[k],
                entry="降速" if k == 6 else "起步",
                survived=bool(row[last, -1]),
                speed=float(measure[:, 3].mean()),
                lateral_m=float(abs(xy @ cross)),
                yaw_deg=float(
                    abs(np.rad2deg(np.unwrap(cruise[:, 2])[-1] - yaw + 2 * np.pi) % 360)
                ),
                palm_mean_deg=measure[:, 12:14].mean(0).tolist(),
                excess_deg=measure[:, 14:16].mean(0).tolist(),
                outside_fraction=(measure[:, 14:16] > 0).mean(0).tolist(),
                standing_deg=row[:50, 16:18].mean(0).tolist(),
                elbow_deg=measure[:, 18:20].mean(0).tolist(),
                steps=count_steps(cruise[:, 6:8], advance),
                stop_s=stop_delay(settled) if row[last, -1] else None,
            )
        )
        a = result[-1]["yaw_deg"]
        result[-1]["yaw_deg"] = min(a, 360 - a)
    return result


@torch.inference_mode()
def main(full_grid):
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    device = c.setup_device("cuda:0")
    actor, rep, _ = c.evaluation_actor(
        c.STANDING_POSE, c.DISTILLATION_CHECKPOINTS / "step-080000", device
    )
    headings = np.repeat(HEADS, len(GEARS))
    if full_grid:
        grid = c.command_grid()
        sim = c.SpeedSimulation(
            c.STANDING_POSE,
            np.tile(grid, (len(HEADS), 1)),
            np.repeat(HEADS, len(grid)),
            device,
        )
    else:
        sim = c.SpeedSimulation(
            c.STANDING_POSE,
            np.zeros((len(headings), 3)),
            headings,
            device,
            foot_contacts=True,
        )
    try:
        for label, path in selected():
            output = OUT / (label + ("-grid.json" if full_grid else ".json"))
            if output.is_file():
                continue
            actor.load_state_dict(c.load_actor(path / "actor.pt"), strict=True)
            if full_grid:
                res = sim.step_test(actor, rep, grid)
            else:
                r = routes(sim, actor, rep)
                sim.goal.zero_()
                stops = c.keyboard_test(
                    sim, actor, rep, np.tile([0, *GEARS[:6]], len(HEADS)), headings
                )
                res = dict(checkpoint=str(path), routes=r, stops=stops)
            write(output, res)
            print(label, "已评测", flush=True)
    finally:
        sim.env.close()


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--grid", action="store_true")
    main(args.parse_args().grid)
