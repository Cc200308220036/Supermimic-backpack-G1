"""在第一阶段目标范围运行一段有界的 PPO 训练并保存可复核的数据。"""

import argparse
from collections import Counter, deque
from datetime import datetime
import json
import math
from pathlib import Path
from time import perf_counter

from rsl_rl.algorithms import PPO
from rsl_rl.storage import RolloutStorage
import torch
import warp as wp
import yaml

from env.button_env_cfg import ButtonEnv, CONFIGS
from models.button_policy import ButtonEncoder, value_model


def can_advance(window, level):
    if len(window) < window.maxlen or level >= 3:
        return False
    completed = [record for record in window if record["episodes"]]
    if not completed:
        return False
    total = sum(r["episodes"] for r in completed)
    if any(r["successes"] < 0.85 * r["episodes"] for r in completed):
        return False
    if level == 1:
        return sum(r["falls"] for r in completed) < 0.02 * total
    return (
        sum(r["wall_episodes"] for r in completed) < 0.03 * total
        and sum(r["drift_sum"] for r in completed) < 0.03 * total
    )


def save_checkpoint(alg, out, iteration, cfg, level):
    path = out / "ppo.pt"
    tmp = path.with_suffix(".tmp")
    torch.save(dict(**alg.save(), iteration=iteration, config=cfg, level=level), tmp)
    tmp.replace(path)
    return path


@torch.no_grad()
def refit_value_head(alg, env):
    """回报定义改变后，仅用本轮实际终局的折扣回报校准价值输出层。"""
    head = alg.critic.mlp[-1]
    last_input = []

    def capture(_, args):
        last_input.append(args[0])

    handle = head.register_forward_pre_hook(capture)
    live = torch.ones(env.n, device=env.device, dtype=torch.bool)
    complete = torch.zeros_like(live)
    rewards, states, masks = [], [], []
    try:
        for tick in range(env.max_ticks):
            obs = env.observe()
            if tick % 4 == 0:
                alg.critic(obs)
                states.append(last_input.pop())
                masks.append(live.clone())
            u = alg.actor(obs, stochastic_output=True)
            reward, done, timeout, _ = env.step(u)
            rewards.append(torch.where(live, reward, 0.0))
            complete |= live & done & ~timeout
            live &= ~done
            if not live.any():
                break
            if done.any():
                env.reset(done.nonzero().flatten())
    finally:
        handle.remove()
    target = torch.stack(rewards)
    for t in reversed(range(len(target) - 1)):
        target[t] += alg.gamma * target[t + 1]
    y = target[::4].double()
    x = torch.stack(states).double()
    valid = torch.stack(masks) & complete
    heldout = torch.arange(env.n, device=env.device) % 4 == 0
    train, test = valid & ~heldout, valid & heldout
    if not train.any() or not test.any():
        raise RuntimeError("价值校准缺少已结束的独立回合")
    X, Y = x[train], y[train]
    mean, std = X.mean(0), X.std(0).clamp_min(1e-6)
    A = (X - mean) / std
    lhs = A.T @ A
    lhs.diagonal().add_(0.001 * len(Y))
    w = torch.linalg.solve(lhs, A.T @ (Y - Y.mean())) / std
    b = Y.mean() - mean @ w
    old = head(x[test].float()).flatten().double()
    pred = x[test] @ w + b
    before = (old - y[test]).square().mean().sqrt().item()
    after = (pred - y[test]).square().mean().sqrt().item()
    if not math.isfinite(after) or after >= before:
        raise RuntimeError(f"独立回合价值估计误差未改善 {before} -> {after}")
    head.weight.copy_(w[None])
    head.bias.fill_(b.item())
    for param in head.parameters():
        alg.optimizer.state.pop(param, None)
    env.reset(torch.arange(env.n, device=env.device))
    return dict(
        fit_episodes=int((complete & ~heldout).sum()),
        heldout_episodes=int((complete & heldout).sum()),
        rmse_before=before,
        rmse_after=after,
    )


def train(cfg, out, course, resume=None, refit_value=False, start_level=None):
    device = "cuda:0"
    torch.manual_seed(cfg["seed"])
    n, steps = cfg["course_envs" if course else "short_envs"], cfg["steps"]
    iterations = cfg["course_iterations" if course else "short_iterations"]
    window = deque(maxlen=cfg["promotion_window"])
    saved = (
        None
        if resume is None
        else torch.load(resume, map_location=device, weights_only=True)
    )
    if (
        saved is not None
        and not cfg.get("pose_reference")
        and saved["config"].get("pose_reference")
    ):
        cfg["pose_reference"] = saved["config"]["pose_reference"]
    if saved is not None and saved["config"].get("timed_arms"):
        cfg["timed_arms"] = True
    if saved is not None and saved["config"].get("whole_body_reference"):
        cfg["whole_body_reference"] = True
    if saved is not None and saved["config"].get("calm_stand"):
        cfg["calm_stand"] = True
    if saved is not None and saved["config"].get("ref_anchor"):
        cfg["ref_anchor"] = True
    if cfg.get("ref_anchor"):
        cfg["timed_arms"] = True
        cfg["calm_stand"] = False
        cfg["whole_body_reference"] = False
        cfg["init_noise_std"] = 0.15
        cfg["contact_noise_max_std"] = 0.22
        cfg["stage3_noise_max_std"] = 0.15
    elif cfg.get("calm_stand"):
        cfg["timed_arms"] = True
        cfg["whole_body_reference"] = False
        cfg["init_noise_std"] = 0.18
        cfg["contact_noise_max_std"] = 0.25
        cfg["stage3_noise_max_std"] = 0.18
    if cfg.get("timed_arms"):
        # 原高位动作约 8 秒。使按压和回站的奖励覆盖完整动作时段。
        cfg["ppo"]["gamma"] = 0.997
    env = ButtonEnv(n, cfg, device, mixed_starts=course)
    start = 0 if saved is None else saved["iteration"]
    target_level = (
        start_level
        if start_level is not None
        else (1 if saved is None else saved["level"])
    )
    if target_level > 1:
        env.enter_level(target_level)
    obs = env.observe()
    actor = ButtonEncoder(obs, cfg["init_noise_std"]).to(device)
    critic = value_model(obs).to(device)
    alg = PPO(
        actor,
        critic,
        RolloutStorage("rl", n, steps, obs, [32], device),
        device=device,
        **cfg["ppo"],
    )
    if saved is not None:
        alg.load(saved, load_cfg=None, strict=True)
        (out / "resume.json").write_text(
            json.dumps(
                dict(
                    source=str(resume.resolve()),
                    start_iteration=start,
                    level=env.level,
                    learning_rate=alg.learning_rate,
                ),
                indent=2,
            )
            + "\n"
        )
    if refit_value:
        result = refit_value_head(alg, env)
        (out / "value_refit.json").write_text(json.dumps(result, indent=2) + "\n")
        print("价值输出层校准", result, flush=True)
        obs = env.observe()
    initial_std = actor.distribution.log_std_param.detach().exp().mean().item()
    initial = actor.mlp[-1].weight.detach().clone()
    fixed = {name: x.clone() for name, x in env.decoder.state_dict().items()}
    count = Counter()
    reward_sum = torch.zeros((), device=device)
    started = perf_counter()
    for iteration in range(start + 1, start + iterations + 1):
        noise_limit = None
        if env.level >= 2:
            noise_limit = cfg[
                "stage3_noise_max_std" if env.level == 3 else "contact_noise_max_std"
            ]
        elif cfg.get("calm_stand") or cfg.get("ref_anchor"):
            noise_limit = cfg["contact_noise_max_std"]
        if noise_limit is not None:
            actor.limit_exploration(noise_limit)
        counts = Counter()
        with torch.no_grad():
            for _ in range(steps):
                u = alg.act(obs)
                r, done, timeout, events = env.step(u)
                reward_sum += r.sum()
                for key, v in events.items():
                    counts[key] += v.sum()
                # 截断使用复位前的末状态估值，失败回合的后续价值为零。
                new_obs = env.observe()
                target_reward = r.clone()
                if timeout.any():
                    target_reward[timeout] += alg.gamma * critic(
                        new_obs[timeout]
                    ).squeeze(1)
                alg.process_env_step(new_obs, target_reward, done, {})
                if done.any():
                    env.reset(done.nonzero().flatten())
                    new_obs = env.observe()
                obs = new_obs
            alg.compute_returns(obs)
        losses = alg.update()
        if noise_limit is not None:
            actor.limit_exploration(noise_limit)
        if not all(math.isfinite(v) for v in losses.values()):
            raise FloatingPointError(f"第 {iteration} 轮损失异常 {losses}")
        counts = {k: v.item() for k, v in counts.items()}
        counts["mean_u_norm"] = counts.pop("u_norm_sum") / (n * steps)
        counts["mean_pelvis_y_mm"] = 1000.0 * counts.pop("pelvis_abs_y_sum") / (
            n * steps
        )
        count.update(
            {
                k: v
                for k, v in counts.items()
                if k not in ("mean_u_norm", "mean_pelvis_y_mm")
            }
        )
        with (out / "iterations.jsonl").open("a") as f:
            f.write(
                json.dumps(
                    dict(iteration=iteration, level=env.level, **counts, **losses),
                    allow_nan=False,
                )
                + "\n"
            )
        print("训练轮次", iteration, "课程阶段", env.level, counts, losses, flush=True)
        window.append(counts)
        if course and (iteration == start + 1 or iteration % cfg["save_every"] == 0):
            save_checkpoint(alg, out, iteration, cfg, env.level)
        if course and can_advance(window, env.level):
            env.enter_level(env.level + 1)
            window.clear()
            obs = env.observe()
    torch.cuda.synchronize()
    elapsed = perf_counter() - started
    samples = iterations * n * steps
    changed = (actor.mlp[-1].weight - initial).abs().max().item()
    fixed_ok = all(
        torch.equal(fixed[k], v) for k, v in env.decoder.state_dict().items()
    )
    if changed <= 0 or not fixed_ok:
        raise RuntimeError("动作输出层或预训练参数的更新检查失败")
    checkpoint = save_checkpoint(alg, out, iteration, cfg, env.level)
    saved = torch.load(checkpoint, weights_only=True, map_location=device)
    reloaded = ButtonEncoder(obs, cfg["init_noise_std"]).to(device)
    reloaded.load_state_dict(saved["actor_state_dict"])
    with torch.no_grad():
        error = (reloaded(obs) - actor(obs)).abs().max().item()
    if error != 0:
        raise RuntimeError("保存点重载输出有差异")
    report = dict(
        device=torch.cuda.get_device_name(),
        seed=cfg["seed"],
        worlds=n,
        steps_per_iteration=steps,
        iterations=iterations,
        final_iteration=iteration,
        samples=samples,
        elapsed_s=elapsed,
        samples_per_s=samples / elapsed,
        mean_step_reward=reward_sum.item() / samples,
        **count,
        final_losses=losses,
        actor_head_max_change=changed,
        frozen_parameters_equal=fixed_ok,
        reload_max_error=error,
        initial_std=initial_std,
        final_mean_std=actor.distribution.log_std_param.exp().mean().item(),
    )
    (out / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(out, report)


if __name__ == "__main__":
    cfg = yaml.safe_load((CONFIGS / "train_curriculum.yaml").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--course", action="store_true", help="启动三阶段课程")
    parser.add_argument(
        "--resume", type=Path, help="续用课程保存点的动作网络、价值网络和优化器"
    )
    parser.add_argument(
        "--refit-value",
        action="store_true",
        help="回报定义改变时，用实际回报校准旧价值输出层",
    )
    parser.add_argument("--pose-reference", type=Path, help="原工程导出的按键参考姿势")
    parser.add_argument(
        "--timed-arms", action="store_true", help="按中高位原动作的节奏和双臂轨迹训练"
    )
    parser.add_argument("--iterations", type=int, help="本次运行的训练轮数")
    parser.add_argument(
        "--whole-body-reference", action="store_true", help="按同一参考帧协调腿腰和双臂"
    )
    parser.add_argument(
        "--calm-stand",
        action="store_true",
        help="稳定站姿与轻配合模式（伸手包络、小残差上限与全程稳姿奖励）",
    )
    parser.add_argument(
        "--ref-anchor",
        action="store_true",
        help="首帧对齐的动态参考潜变量锚点与极轻平滑残差模式",
    )
    parser.add_argument(
        "--start-level",
        type=int,
        choices=(1, 2, 3),
        help="指定起始课程阶段（默认按保存点或第 1 阶段）",
    )
    args = parser.parse_args()
    if args.ref_anchor:
        cfg["ref_anchor"] = True
        cfg["timed_arms"] = True
        cfg["calm_stand"] = False
        cfg["whole_body_reference"] = False
    elif args.calm_stand:
        cfg["calm_stand"] = True
        cfg["timed_arms"] = True
        cfg["whole_body_reference"] = False
    elif args.whole_body_reference:
        cfg["whole_body_reference"] = True
    if args.timed_arms or args.whole_body_reference:
        cfg["timed_arms"] = True
    if args.pose_reference:
        cfg["pose_reference"] = str(args.pose_reference.resolve(strict=True))
    if args.iterations is not None:
        if args.iterations < 1:
            parser.error("轮数应为正数")
        cfg[
            "course_iterations" if (args.course or args.resume) else "short_iterations"
        ] = args.iterations
    if args.refit_value and args.resume is None:
        parser.error("价值校准需要已有保存点")
    if args.resume is not None:
        args.course = True
    mode = "course" if args.course else "short"
    out = (
        Path(__file__).resolve().parents[1]
        / "runs"
        / datetime.now().strftime(f"ppo-{mode}-%Y%m%d-%H%M%S-%f")
    )
    out.mkdir(parents=True)
    wp.init()
    with torch.cuda.stream(wp.stream_to_torch(wp.get_stream("cuda:0"))):
        train(
            cfg,
            out,
            args.course,
            args.resume,
            args.refit_value,
            start_level=args.start_level,
        )
