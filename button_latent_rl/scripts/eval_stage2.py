"""第二阶段单回合配对评测。按物理子步归因首次违规接触，区分足部位置和接触点运动。"""

import argparse
import json
from pathlib import Path

import torch
import warp as wp

from env.button_env_cfg import ButtonEnv
from env.task_state import Stage
from models.button_policy import ButtonEncoder


class ContactDiagnostics:
    def __init__(self, env):
        s = self.s = env.scene
        m = s.model
        n = env.n
        self.wall = m.geom("wall_geom").id
        self.cap = m.geom("button_cap").id
        self.body = torch.tensor(m.geom_bodyid, device=env.device).long()
        self.root = torch.tensor(m.body_rootid, device=env.device).long()
        self.first = torch.full((n,), -1, device=env.device, dtype=torch.long)
        self.phase = self.first.clone()
        self.load = torch.zeros(n, 2 * m.ngeom, device=env.device)
        self.live = torch.ones_like(self.first, dtype=torch.bool)
        self.env = env
        self.slip_path = torch.zeros(n, 2, device=env.device)

    def __call__(self, world, a, b, force, bad):
        s = self.s
        self.load.zero_()
        obj_a = (a == self.wall) | (a == self.cap)
        target = torch.where(obj_a, a, b)
        part = torch.where(obj_a, b, a) + (target == self.cap).long() * s.model.ngeom
        self.load.index_put_((world[bad], part[bad]), force[bad], accumulate=True)
        first = (self.first < 0) & self.live & (self.load.sum(1) > 1.0)
        self.first[first] = self.load[first].argmax(1)
        self.phase[first] = self.env.task.stage[first]
        foot = torch.where(s.ground[a], b, a)
        side = s.foot_side[foot]
        use = (s.ground[a] | s.ground[b]) & (side > 0) & self.live[world] & (force > 0)
        w = world[use]
        body = self.body[foot[use]]
        vel = s.data.cvel[w, body]
        pos = wp.to_torch(s.sim.wp_data.contact.pos)[: len(world)][use]
        offset = pos - s.data.subtree_com[w, self.root[body]]
        vxy = (vel[:, 3:] + torch.cross(vel[:, :3], offset, dim=1))[:, :2]
        idx = (w, side[use] - 1)
        weight = torch.zeros_like(self.slip_path)
        weighted = torch.zeros_like(weight)
        weight.index_put_(idx, force[use], accumulate=True)
        weighted.index_put_(idx, force[use] * vxy.norm(dim=1), accumulate=True)
        self.slip_path += 0.005 * torch.where(
            weight > 1.0, weighted / weight.clamp_min(1.0), 0.0
        )


@torch.no_grad()
def evaluate(checkpoint, sampled):
    device, n = "cuda:0", 2048
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    torch.manual_seed(2718)
    env = ButtonEnv(n, saved["config"], device, mixed_starts=True)
    env.enter_level(2)
    actor = (
        ButtonEncoder(env.observe(), saved["config"]["init_noise_std"])
        .to(device)
        .eval()
    )
    actor.load_state_dict(saved["actor_state_dict"])
    s = env.scene
    diag = ContactDiagnostics(env)
    s.contact_observer = diag
    live = diag.live
    peak = torch.zeros_like(env.max_drift)
    crossing = torch.full_like(env.task.stage, -1)
    crossing_air = torch.zeros_like(live)
    yaw_at_cross = torch.zeros_like(peak)
    stats = {
        key: 0
        for key in (
            "episodes",
            "successes",
            "triggers",
            "failures",
            "falls",
            "wall_failures",
            "timeouts",
            "wall_episodes",
        )
    }
    goal = env.goal_local.clone()
    for tick in range(int(env.episode_ticks.max().item())):
        # 相同拍使用相同的观测噪声和探索采样，不受已结束环境数影响。
        torch.manual_seed(10000 + tick)
        stage = env.task.stage
        u = actor(env.observe(), stochastic_output=sampled)
        _, done, _, events = env.step(u)
        disp = (s.data.site_xpos[:, env.feet, :2] - env.foot_start[:, :, :2]).norm(
            dim=2
        )
        dist, foot = disp.max(1)
        peak = torch.where(live, torch.maximum(peak, dist), peak)
        cross = (crossing < 0) & live & (dist > 0.03)
        crossing[cross] = stage[cross]
        side = foot[:, None]
        crossing_air[cross] = env.forces[:, 2:4].gather(1, side).flatten()[cross] <= 1.0
        angle = (env.foot_yaw() - env.foot_heading).gather(1, side).flatten()
        yaw_at_cross[cross] = (
            torch.atan2(angle.sin(), angle.cos()).abs()[cross].rad2deg()
        )
        for key in stats:
            stats[key] += int((events[key] & live).sum())
        live &= ~done
        if not live.any():
            break
        if done.any():
            env.reset(done.nonzero().flatten())
    assert stats["episodes"] == n
    first = diag.first[diag.first >= 0]
    assert len(first) == stats["wall_episodes"]
    parts = {}
    for i, k in zip(*first.unique(return_counts=True)):
        target, g = divmod(int(i), s.model.ngeom)
        parts[s.model.geom(g).name + (" / cap" if target else " / wall")] = int(k)

    def phases(x):
        return {st.name: int((x == st).sum()) for st in Stage}

    near = goal[:, 0] < 0.42
    return dict(
        iteration=saved["iteration"],
        level=2,
        sampled=sampled,
        seed=2718,
        **stats,
        mean_max_foot_m=peak.mean().item(),
        over_3cm=int((peak > 0.03).sum()),
        mean_peak_foot_contact_path_m=diag.slip_path.max(1).values.mean().item(),
        first_wall_by_part=parts,
        first_wall_by_stage=phases(diag.phase),
        near_wall_rate=(diag.first[near] >= 0).float().mean().item(),
        far_wall_rate=(diag.first[~near] >= 0).float().mean().item(),
        first_3cm_by_stage=phases(crossing),
        first_3cm_unloaded=int(crossing_air.sum()),
        mean_abs_yaw_deg_at_3cm=(
            yaw_at_cross[crossing >= 0].mean().item() if (crossing >= 0).any() else None
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    wp.init()
    with torch.cuda.stream(wp.stream_to_torch(wp.get_stream("cuda:0"))):
        result = [evaluate(args.checkpoint, sampled) for sampled in (False, True)]
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result)
