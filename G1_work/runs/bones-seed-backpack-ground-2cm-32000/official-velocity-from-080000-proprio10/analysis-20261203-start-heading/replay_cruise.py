"""复用原评测条件，补存逐帧状态、动作和脚部接触力。"""
import json
from pathlib import Path
import sys

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
EXPERIMENT = OUT.parent
WORK = next(p for p in OUT.parents if p.name == "G1_work")
sys.path[:0] = [str(WORK), str(EXPERIMENT / "navigation-mixed-50000/evaluation-20261203")]
import evaluate_speed as old


def weights():
    previous = EXPERIMENT / "navigation-mixed-50000/logs/SuperMimic-GenCoord-G1/2026-12-03_00-44-21/checkpoints"
    latest = EXPERIMENT / "navigation-heading-10000/logs/SuperMimic-GenCoord-G1/2026-12-03_10-05-30/checkpoints/step-010000"
    return {"mixed40000": previous / "step-040000", "mixed50000": previous / "step-050000", "heading10000": latest}


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    controls = old.controls
    device = controls.setup_device("cuda:0")
    actor, rep, _ = controls.evaluation_actor(controls.STANDING_POSE, controls.DISTILLATION_CHECKPOINTS / "step-080000", device)
    commands = np.array(old.CRUISE)
    goals = np.tile(commands, (4, 1))
    headings = np.repeat(controls.HEADINGS, len(commands))
    sim = controls.SpeedSimulation(controls.STANDING_POSE, goals, headings, device, foot_contacts=True)
    target = sim.goal.new_tensor(goals)
    try:
        for label, path in weights().items():
            actor.load_state_dict(controls.load_actor(path / "actor.pt"), strict=True)
            state = sim.reset()
            alive = torch.ones(len(goals), dtype=torch.bool, device=device)
            states = [state.clone()]
            actions, forces, velocities = [], [], []
            for i in range(850):
                sim.goal.copy_(target * np.clip((i - 49) / 50, 0, 1))
                state = sim.advance(actor, rep, state, alive)
                states.append(state.clone())
                actions.append(sim.raw.action_manager.action.clone())
                forces.append(sim.raw.scene["evaluation_feet"].data.force[..., 2].abs().clone())
                velocities.append(sim.measured_velocity(state))
            arrays = dict(state=torch.stack(states).transpose(0, 1).cpu().numpy(),
                          action=torch.stack(actions).transpose(0, 1).cpu().numpy(),
                          force=torch.stack(forces).transpose(0, 1).cpu().numpy(),
                          velocity=torch.stack(velocities).transpose(0, 1).cpu().numpy(),
                          survived=alive.cpu().numpy(), goals=goals, headings=headings)
            np.savez_compressed(OUT / f"{label}-cruise.npz", **arrays)
            print(label, "完成", int(alive.sum()), "/", len(goals), flush=True)
        (OUT / "replay-conditions.json").write_text(json.dumps(dict(
            checkpoints={k: str(v) for k, v in weights().items()},
            stance=str(controls.STANDING_POSE), control_dt=0.02, seed=42,
            headings=headings.tolist(), commands=goals.tolist(),
            schedule="1 秒零速，1 秒线性加速，15 秒恒速",
            physics="原有 SpeedSimulation；增加脚部接触力记录"), ensure_ascii=False, indent=2) + "\n")
    finally:
        sim.env.close()


if __name__ == "__main__":
    main()
