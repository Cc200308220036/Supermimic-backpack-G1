"""Run the headless P1 checks on CUDA with a generated stock G1 reference."""

from __future__ import annotations

import argparse
import os
import statistics
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from time import perf_counter
from unittest.mock import patch


def check_cuda(torch, device):
    x = torch.arange(1, 257, device=device, dtype=torch.float32).reshape(16, 16)
    actual = x @ x.T
    torch.testing.assert_close(actual.cpu(), x.cpu() @ x.cpu().T, atol=0, rtol=0)
    print(f"CUDA matmul passed, checksum={actual.sum().item():.0f}")


def check_warp(torch, wp, mujoco, device):
    from mjlab.sim import MujocoCfg, Simulation, SimulationCfg

    model = mujoco.MjModel.from_xml_string("""
    <mujoco>
      <worldbody>
        <geom type="plane" size="1 1 .1"/>
        <body pos="0 0 .2">
          <freejoint/>
          <geom type="sphere" size=".05" mass="1"/>
        </body>
      </worldbody>
    </mujoco>
    """)
    start = perf_counter()
    sim = Simulation(2, SimulationCfg(mujoco=MujocoCfg(timestep=0.002)), model, device)
    wp.synchronize_device(device)
    print(f"Warp init + compile/cache load + graph capture: {perf_counter() - start:.6f}s")
    assert sim.step_graph is not None and sim.reset_graph is not None
    before = sim.data.qpos.clone()
    start = perf_counter()
    sim.step()
    wp.synchronize_device(device)
    print(f"Warp first step: {perf_counter() - start:.6f}s")
    start = perf_counter()
    for _ in range(499):
        sim.step()
    wp.synchronize_device(device)
    print(f"Warp steady step mean (499 steps, 2 worlds): {(perf_counter() - start) / 499:.6f}s")
    after = sim.data.qpos.clone()
    assert after.is_cuda and torch.isfinite(after).all()
    torch.testing.assert_close(after[:, 2], torch.full_like(after[:, 2], 0.05), atol=0.005, rtol=0)
    sim.reset()
    wp.synchronize_device(device)
    torch.testing.assert_close(sim.data.qpos.clone(), before)
    print(f"Warp contact + CUDA graph reset passed, final sphere height={after[:, 2].tolist()}")


def write_reference(cfg, path):
    import numpy as np

    robot = cfg.scene.entities["robot"].build()
    qpos = np.asarray(robot.spec.key("init_state").qpos, dtype=np.float32)
    joint_names = np.asarray(robot.joint_names)
    assert qpos.shape == (7 + len(joint_names),)
    frames = 64
    np.savez(
        path,
        fps=1 / (cfg.sim.mujoco.timestep * cfg.decimation),
        joint_names=joint_names,
        root_pos_w=np.tile(qpos[:3], (frames, 1)),
        root_quat_w=np.tile(qpos[3:7], (frames, 1)),
        root_lin_vel_w=np.zeros((frames, 3), dtype=np.float32),
        root_ang_vel_w=np.zeros((frames, 3), dtype=np.float32),
        joint_pos=np.tile(qpos[7:], (frames, 1)),
        joint_vel=np.zeros((frames, len(joint_names)), dtype=np.float32),
    )


def measure_updates(torch, learner, label):
    update = learner.update
    elapsed = []

    def measured(batches):
        torch.cuda.synchronize()
        start = perf_counter()
        stats = update(batches)
        torch.cuda.synchronize()
        duration = perf_counter() - start
        elapsed.append(duration)
        scalars = {key: value.item() for key, value in stats.items()}
        assert all(torch.isfinite(value).all() for value in stats.values()), scalars
        if label == "policy":
            assert scalars["Policy/grad_norm"] > 0, scalars
        print(f"{label} update {len(elapsed)}: {duration:.6f}s {scalars}", flush=True)
        return stats

    learner.update = measured
    return elapsed


def check_training(torch, run_dir, device):
    import mjlab.tasks  # noqa: F401
    import supermimic.tasks  # noqa: F401
    from mjlab.tasks.registry import load_env_cfg
    from supermimic.learners.policy_learner import ActorCriticPolicyLearnerCfg
    from supermimic.learners.wm_learner import WorldModelLearnerCfg
    from supermimic.runners import supermimic_runner as upstream
    from supermimic.scripts.train_utils import create_env, setup_device

    torch.cuda.reset_peak_memory_stats()
    setup_device(device)
    task = "SuperMimic-GenCoord-G1"
    env_cfg = load_env_cfg(task, play=False)
    env_cfg.seed = 42
    motion = env_cfg.commands["motion"]
    motion.sampling_mode = "start"
    reference = run_dir / "synthetic-stock-g1.npz"
    write_reference(env_cfg, reference)
    motion.motion_file = str(reference)
    cfg = upstream.SuperMimicRunnerCfg(
        run_name="p1-synthetic-stock-g1",
        actor_obs="proprio",
        history_length=10,
        buffer_size=16,
        dynamics_hidden_dims=(32, 32),
        actor_hidden_dims=(32, 32),
        critic_hidden_dims=(32, 32),
        latent_dim=8,
        wm=WorldModelLearnerCfg(num_batches=1, batch_size=4, horizon=3),
        policy=ActorCriticPolicyLearnerCfg(num_batches=1, batch_size=4, horizon=2),
        replay_ratio=3,
        log_interval=1,
        save_interval=8,
        max_iterations=9,
        sampling_mode="start",
    )
    start = perf_counter()
    env = create_env(env_cfg, num_envs=4, device=device)
    runner = upstream.SuperMimicRunner(env, cfg, task, registry_name=None, device=device)
    torch.cuda.synchronize()
    print(f"Stock G1 env + runner init: {perf_counter() - start:.6f}s")
    world_model = runner.world_model_learner
    policy = runner.policy_learner
    models = {"dynamics": runner._wm.dynamics, "actor": policy.actor, "critic": policy.critic}
    initial = {name: [p.detach().clone() for p in module.parameters()] for name, module in models.items()}
    updates = (
        (world_model, "world model", measure_updates(torch, world_model, "world model")),
        (policy, "policy", measure_updates(torch, policy, "policy")),
    )
    start = perf_counter()
    # The upstream helper uses the public W&B API even after offline log_artifact.
    # Skip only that helper in P1; the real runner still writes all local files.
    with patch.object(upstream, "log_model_artifact", return_value=None):
        runner.run()
    torch.cuda.synchronize()
    print(f"Stock G1 runner loop + logs + export: {perf_counter() - start:.6f}s")
    for learner, name, elapsed in updates:
        assert len(elapsed) >= 6 and learner._captured_update._graph is not None
        print(f"{name}: first={elapsed[0]:.6f}s capture={elapsed[3]:.6f}s "
              f"steady median={statistics.median(elapsed[4:]):.6f}s")
    for name, module in models.items():
        assert any(not torch.equal(before, after) for before, after in
                   zip(initial[name], module.parameters(), strict=True)), name
        assert all(torch.isfinite(param).all() for param in module.parameters()), name

    (log_dir,) = (run_dir / "logs" / task).iterdir()
    for name in ("world_model", "actor", "critic"):
        path = log_dir / f"{name}.pt"
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if name == "world_model":
            expected = runner._wm.bundle()
        else:
            expected = models[name].state_dict()
        torch.testing.assert_close(payload, expected, check_device=False)
        print(f"Checkpoint CPU reload passed: {path} ({path.stat().st_size} bytes)")
    (offline_log,) = run_dir.glob("wandb/offline-run-*/*.wandb")
    assert offline_log.stat().st_size > 0
    print(f"W&B offline record: {offline_log} ({offline_log.stat().st_size} bytes)")
    print(f"PyTorch peak allocated/reserved: {torch.cuda.max_memory_allocated() / 2**20:.1f}/"
          f"{torch.cuda.max_memory_reserved() / 2**20:.1f} MiB (excludes Warp and driver allocations)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=False)
    os.chdir(run_dir)
    for key in ("DISPLAY", "WAYLAND_DISPLAY", "WANDB_API_KEY"):
        os.environ.pop(key, None)
    os.environ.update(
        WANDB_MODE="offline",
        WANDB_DIR=str(run_dir),
        MUJOCO_GL="egl",
        TORCHINDUCTOR_CACHE_DIR=str(run_dir / "inductor-cache"),
        TRITON_CACHE_DIR=str(run_dir / "triton-cache"),
    )

    import mjlab  # Set upstream headless defaults before importing MuJoCo.
    import mujoco
    import mujoco_warp
    import supermimic
    import torch
    import triton
    import wandb
    import warp as wp

    workspace = Path(__file__).resolve().parents[2]
    for module, repo in ((mjlab, "mjlab_research"), (supermimic, "supermimic-main")):
        path = Path(module.__file__).resolve()
        assert path.is_relative_to(workspace / repo), path
        print(subprocess.check_output(["git", "-C", workspace / repo, "rev-parse", "HEAD"], text=True).strip())
    print(f"Python {sys.version} at {sys.executable} (base {sys.base_prefix})")
    for distribution, module in (
        ("mjlab", mjlab), ("supermimic", supermimic), ("mujoco-core", mujoco),
        ("mujoco-warp", mujoco_warp), ("torch", torch), ("triton", triton),
        ("wandb", wandb), ("warp-lang", wp),
    ):
        print(f"{distribution} {metadata.version(distribution)}: {module.__file__}")
    device = "cuda:0"
    assert torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)
    print(f"CUDA build {torch.version.cuda}; {torch.cuda.get_device_properties(device)}")
    wp.config.kernel_cache_dir = str(run_dir / "warp-cache")
    wp.init()
    assert wp.get_device(device).is_cuda
    check_cuda(torch, device)
    check_warp(torch, wp, mujoco, device)
    check_training(torch, run_dir, device)
    print("P1 runtime checks passed.")


if __name__ == "__main__":
    main()
