"""同一批初始姿态和键位下复核按压、收手与回站，一环境一回合。"""

import argparse
import json
from pathlib import Path

import torch
import warp as wp

from env.button_env_cfg import ButtonEnv
from env.task_state import Stage
from models.button_policy import ButtonEncoder


@torch.no_grad()
def evaluate(saved, seed, zero_return=False):
    n, device = 2048, "cuda:0"
    torch.manual_seed(seed)
    env = ButtonEnv(n, saved["config"], device, mixed_starts=True)
    actor = (
        ButtonEncoder(env.observe(), saved["config"]["init_noise_std"])
        .to(device)
        .eval()
    )
    actor.load_state_dict(saved["actor_state_dict"])
    live = torch.ones(n, device=device, dtype=torch.bool)
    measures = {
        key: torch.zeros_like(live)
        for key in (
            "push",
            "trigger",
            "settle",
            "success",
            "success_hand_within_10cm",
            "timeout",
            "failed",
            "fall",
            "released",
            "gap_clear",
            "hand_home",
        )
    }
    start_error = torch.zeros(n, device=device)
    closest = torch.full_like(start_error, torch.inf)
    first_trigger_tick = torch.zeros_like(start_error)
    for tick in range(1, int(env.episode_ticks.max().item()) + 1):
        old = env.task.stage
        u = actor(env.observe())
        if zero_return:
            u[old >= Stage.RETRACT] = 0
        _, done, _, events = env.step(u)
        hand = env.hand_front()
        error = (hand - env.idle).norm(dim=1)
        trigger = live & events["triggers"]
        start_error[trigger] = error[trigger]
        first_trigger_tick[trigger] = tick
        retract = live & (old == Stage.RETRACT)
        closest = torch.where(retract, torch.minimum(closest, error), closest)
        for key, event in (
            ("push", "reached_push"),
            ("trigger", "triggers"),
            ("success", "successes"),
            ("timeout", "timeouts"),
            ("failed", "failures"),
            ("fall", "falls"),
        ):
            measures[key] |= live & events[event]
        measures["settle"] |= live & (env.task.stage == Stage.SETTLE)
        measures["released"] |= retract & (
            env.scene.data.qpos[:, env.scene.slide] <= 0.002
        )
        measures["gap_clear"] |= retract & (
            ((env.face - hand) * env.inward).sum(1) > 0.10
        )
        measures["hand_home"] |= retract & (error < 0.10)
        measures["success_hand_within_10cm"] |= (
            live & events["successes"] & (error < 0.10)
        )
        live &= ~done
        if not live.any():
            break
        if done.any():
            env.reset(done.nonzero().flatten())
    assert not live.any()
    result = {key: int(value.sum()) for key, value in measures.items()}
    assert result["success"] + result["failed"] + result["timeout"] == n
    mask = measures["trigger"] & closest.isfinite()
    if mask.any():
        result.update(
            median_home_distance_at_trigger_m=start_error[mask].median().item(),
            median_nearest_home_m=closest[mask].median().item(),
            median_trigger_s=0.02 * first_trigger_tick[mask].median().item(),
        )
    return dict(
        iteration=saved["iteration"],
        level=1,
        seed=seed,
        episodes=n,
        zero_residual_after_trigger=zero_return,
        **result,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--zero-return", action="store_true")
    args = parser.parse_args()
    saved = torch.load(args.checkpoint, map_location="cuda:0", weights_only=True)
    wp.init()
    with torch.cuda.stream(wp.stream_to_torch(wp.get_stream("cuda:0"))):
        result = evaluate(saved, 2718, args.zero_return)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result)
