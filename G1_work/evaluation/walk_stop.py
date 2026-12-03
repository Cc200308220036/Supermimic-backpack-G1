"""原生 MuJoCo 走停、参考动作与按钮对照。"""

import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch
from mjlab.scene import Scene

from deploy.native_actor import NativeMotionController
from deploy.run_motion import Reference, rotation
from training.fs2_capacity import read_checkpoint_metadata
from training.p4_config import ROOT, make_env_cfg, put_json
from training.velocity_command import UPRIGHT, walk_stop

REFERENCE_SUITE = ROOT / "runs/bones-seed-paper-129514-20261127/task-evaluation-20-20261128"
DT = .02


def read_contacts(controller, data):
    load = np.zeros(2)
    slip = []
    other = False
    model = controller.model
    for i, c in enumerate(data.contact):
        pair = set(c.geom)
        if not pair & controller.ground_geoms:
            continue
        force = np.empty(6)
        mujoco.mj_contactForce(model, data, i, force)
        if force[0] <= 1.0:
            continue
        for side, geoms in enumerate(controller.foot_geoms):
            if pair & geoms:
                load[side] += force[0]
                body = model.geom_bodyid[next(iter(pair & geoms))]
                jac = np.empty((3, model.nv))
                mujoco.mj_jac(model, data, jac, None, c.pos, body)
                slip.append(np.linalg.norm((c.frame.reshape(3, 3) @ (jac @ data.qvel))[1:]))
                break
        else:
            other = True
    return load, slip, other


def full_state(c, d):
    return np.r_[d.qpos[:7], d.qpos[c.qpos], d.qvel[:3], rotation(d.qpos[3:7]) @ d.qvel[3:6], d.qvel[c.qvel]]


def world_model(c, checkpoint, meta):
    from supermimic.representations import create_representation
    from training.paper_models import PaperDynamics
    layout = c.layout
    rep = create_representation("gencoord", full_state_dim=71, num_actions=29, dt=DT, decimation=4,
                                default_joint_pos=torch.tensor(c.default_pos).float(), actor_obs_mode="proprio")
    values = {"foot_friction": [1.], "base_com": c.model.body_ipos[c.anchor], "encoder_bias": c.bias}
    context = np.concatenate([(np.array(values[s["name"]]) - s["mean"]) / s["scale"] for s in layout["sim_context"]])
    context = torch.tensor(context, device=c.device, dtype=torch.float32)
    model = PaperDynamics(rep, 29, len(context), torch.tensor(c.scale[None]), torch.tensor(c.offset[None]),
                          meta["runner"]["dynamics_hidden_dims"]).to(c.device).eval()
    model.load_state_dict(torch.load(checkpoint / "world_model.pt", map_location=c.device, weights_only=True)["dynamics"])
    return rep, model, context


def predict_errors(wm, states, actions):
    rep, model, context = wm
    full = torch.tensor(np.asarray(states), device=context.device, dtype=torch.float32)
    actual = rep.represent(full)
    with torch.no_grad():
        _, next_rep = model(actual[:-1], torch.tensor(np.asarray(actions), device=context.device),
                            full[:-1, :7], context.expand(len(actions), -1))
    return (next_rep[:, 4:6] - actual[1:, 4:6]).norm(dim=-1).cpu().numpy()


def support_travel(feet, loaded):
    """每只脚在同一连续承重期内相对首次承重位置的最大水平位移。"""
    start = feet[0].copy()
    previous = np.zeros(2, dtype=bool)
    maxima = np.zeros(2)
    for position, contact in zip(feet, loaded, strict=True):
        landed = contact & ~previous
        start[landed] = position[landed]
        maxima = np.maximum(maxima, np.linalg.norm(position - start, axis=-1) * contact)
        previous = contact
    return maxima.tolist()


def phase_errors(wm, states, actions, phases, contact):
    errors = predict_errors(wm, states, actions)
    switch = np.any(contact[1:] != contact[:-1], axis=-1)
    groups = {"start": phases == 1, "support_change": (phases == 2) & np.r_[False, switch],
              "braking": phases == 3, "standing": (phases == 0) | (phases == 4)}
    summary = {name: {"steps": int(mask.sum()), "mean": float(errors[mask].mean()) if mask.any() else None}
               for name, mask in groups.items()}
    return errors, summary


def rollout(c, ref, pose, gear, repeats, wm, trace_file=None, *, reference_action=None):
    data = c.reset(ref)
    if pose == "adjusted":
        # A two-degree bilateral knee bend, with compensating hip and ankle pitch.
        for j, name in enumerate(c.layout["joint_names"]):
            delta = 2 if "knee" in name else -1 if "hip_pitch" in name or "ankle_pitch" in name else 0
            data.qpos[c.qpos[j]] += np.deg2rad(delta)
    data.qvel[:] = 0
    mujoco.mj_forward(c.model, data)
    history = np.repeat(c.sensor(data, rotation(data.qpos[3:7]), np.zeros(29))[None], 10, axis=0)
    stand, ramp, hold, brake, rest = 60, 25, 125, 25, 125
    cycle = ramp + hold + brake + rest
    n = stand + repeats * cycle if gear else 1000
    schedule = torch.tensor([stand, ramp, hold, brake, rest, gear]).expand(n, -1).clone()
    if repeats > 1:
        schedule[:, -1] = torch.tensor([(.15, .30, .50)[max(0, t - stand) // cycle % 3] for t in range(n)])
    goals, phases = walk_stop(torch.arange(n), schedule)
    goals, phases = goals.numpy(), phases.numpy()
    actions, torso_rates, loads, velocities, tilt, other_hits, slides, targets = [], [], [], [], [], [], [], []
    states, feet = [full_state(c, data)], [data.xpos[c.feet, :2].copy()]
    initial_load = read_contacts(c, data)[0]
    torso = c.model.body("robot/torso_link").id
    fall = None
    for t, goal in enumerate(goals):
        action = (c.velocity_action(history, goal) if reference_action is None
                  else reference_action(data, history, goal))
        data.ctrl[c.ctrl] = c.offset + c.scale * action - c.bias
        for _ in range(c.layout["decimation"]):
            mujoco.mj_step(c.model, data)
        mujoco.mj_forward(c.model, data)
        state = full_state(c, data)
        if not np.isfinite(state).all():
            raise ValueError(f"仿真状态异常，控制步 {t}")
        states.append(state)
        base = rotation(data.qpos[3:7])
        history[:-1] = history[1:]
        history[-1] = c.sensor(data, base, action)
        velocities.append(np.r_[base.T @ data.qvel[:3], data.qvel[5]])
        rot = data.xmat[torso].reshape(3, 3)
        tilt.append(np.arccos(np.clip(rot[2, 2], -1, 1)))
        twist = np.empty(6)
        mujoco.mj_objectVelocity(c.model, data, mujoco.mjtObj.mjOBJ_BODY, torso, twist, 1)
        torso_rates.append(twist[:2].copy())
        load, slip, other = read_contacts(c, data)
        loads.append(load)
        slides.extend(slip)
        other_hits.append(other)
        actions.append(action)
        targets.append(data.ctrl[c.ctrl].copy())
        feet.append(data.xpos[c.feet, :2].copy())
        if state[2] < .48 or rot[2, 2] < UPRIGHT:
            fall = int(phases[t])
            break
    v, loads, feet, states = map(np.asarray, (velocities, loads, feet, states))
    n = len(v)
    goals, phases = goals[:n], phases[:n]
    contact = loads > 0
    quiet = (np.linalg.norm(v[:, :2], axis=-1) < .05) & (abs(v[:, 3]) < .10) & contact.all(axis=-1)
    wm_error, errors_by_phase = phase_errors(wm, states, actions, phases, contact)
    cycles = []
    if gear:
        for i in range(repeats):
            start = stand + i * cycle
            first_hold, zero, end = start + ramp, start + ramp + hold + brake - 1, min(n, start + cycle)
            if start >= n:
                break
            peak = schedule[start, -1].item()
            hold_v = v[first_hold:min(end, first_hold + hold), 0]
            reached = np.flatnonzero(v[start:min(end, first_hold + hold), 0] >= peak * .9)
            stable = next((j for j in range(zero, end - 49) if quiet[j:j + 50].all()), None)
            until = stable if stable is not None else end - 1
            # Position before the first zero-target integration is the brake origin.
            after = states[zero + 1:until + 2, :2] - states[zero:zero + 1, :2] if end > zero else []
            direction = rotation(states[min(zero, n), 3:7])[:2, 0]
            cycles.append({"target": peak, "hold_mean_m_s": float(hold_v.mean()) if len(hold_v) else None,
                           "hold_mae_m_s": float(np.abs(hold_v - peak).mean()) if len(hold_v) else None,
                           "reach_90pct_s": float((reached[0] + 1) * DT) if len(reached) else None,
                           "stable_onset_s": (stable - zero + 1) * DT if stable is not None else None,
                           "forward_after_zero_m": float(max(0, np.max(after @ (direction / np.linalg.norm(direction))))) if len(after) else None,
                           "landings_after_zero": int((contact[zero:until + 1] & ~contact[zero-1:until]).sum()) if end > zero else None})
    if trace_file:
        np.savez_compressed(trace_file, state=states, action=actions, target=goals, phase=phases, load=loads,
                            wm_horizontal_error=wm_error)
    ankle = [j for j, name in enumerate(c.layout["joint_names"]) if "ankle_pitch" in name]
    return {"steps": n, "fall_phase": fall, "cycles": cycles, "initial_foot_load_N": initial_load.tolist(),
            "first_nonfoot_load_s": next(((i+1)*DT for i, hit in enumerate(other_hits) if hit), None),
            "double_support_fraction": float(contact.all(-1).mean()),
            "normal_load_share": (loads.sum(0) / max(loads.sum(), 1.)).tolist(),
            "support_ankle_max_displacement_m": support_travel(feet[1:], contact),
            "pelvis_travel_m": float(np.linalg.norm(states[-1, :2] - states[0, :2])),
            "max_torso_tilt_deg": float(np.rad2deg(max(tilt))),
            "torso_roll_pitch_rate_rms": np.sqrt(np.mean(np.square(torso_rates), axis=0)).tolist(),
            "ankle_target_delta_p95_rad": np.quantile(abs(np.diff(np.asarray(targets)[:, ankle], axis=0)), .95, axis=0).tolist() if n > 1 else None,
            "ankle_max_travel_m": np.linalg.norm(feet - feet[0], axis=-1).max(axis=0).tolist(),
            "loaded_contact_tangential_p95_m_s": float(np.quantile(slides, .95)) if slides else None,
            "wm_one_step_horizontal_mae_m_s": errors_by_phase}


@torch.no_grad()
def actor_changes(controller, initial):
    original = torch.load(initial / "actor.pt", map_location="cpu", weights_only=True)
    current = controller.session.state_dict()
    if original.keys() != current.keys():
        raise ValueError("动作网络的参数或观测统计量结构发生了变化")
    changes = {}
    for name, tensor in current.items():
        delta = (tensor.cpu() - original[name]).abs().max().item()
        if not np.isfinite(delta):
            raise ValueError(f"动作网络存在非有限参数 {name}")
        group = name.rsplit(".", 1)[0] if name.startswith("goal_normalizers") else name.split(".")[0]
        if name.startswith("encoders."):
            group = ".".join(name.split(".")[:2])
        changes[group] = max(changes.get(group, 0), delta)
        if delta and group not in ("encoders.velocity", "goal_normalizers.velocity"):
            raise ValueError(f"参考动作路径发生变化 {name}")
    if changes["encoders.velocity"] == 0:
        raise ValueError("速度编码器参数尚未更新")
    return changes


def evaluate(checkpoint, output, *, references=True):
    sys.path.insert(0, str(REFERENCE_SUITE))
    import record_native_comparison as suite
    from press_buttons import controller_config, fixture_model, measure
    output.mkdir(parents=True, exist_ok=True)
    meta = read_checkpoint_metadata(checkpoint)
    clips = suite.select_clips()
    cfg = make_env_cfg(meta["config"], clips)
    model = Scene(cfg.scene, "cpu").compile()
    suite.nominal_physics(cfg, model)
    config = controller_config(meta, model, clips)
    c = NativeMotionController.from_checkpoint(output, config, model, checkpoint, meta["config"]["device"])
    wm = world_model(c, checkpoint, meta)
    report = {"round": meta["completed_rounds"], "parity": c.parity, "poses": {}, "reference": {}}
    for pose in ("original", "mirrored", "adjusted"):
        clip = next(row for row in clips if row["video_id"] == ("shift-other" if pose == "mirrored" else "shift-one"))
        ref = Reference(output, clip, meta["layout"])
        results = {}
        for test, gear, repeats in (("stand", 0., 1), ("slow", .15, 1), ("medium", .30, 1), ("fast", .50, 1),
                                     ("repeated", .30, 10)):
            results[test] = rollout(c, ref, pose, gear, repeats, wm, output / f"{pose}-{test}.npz")
        report["poses"][pose] = results
        put_json(output / "results.json", report)
    if "walk_stop" in meta["config"]:
        # Score both dynamics models on the very same real controls and states.
        initial = Path(meta["initial_checkpoint"])
        report["actor_max_change_from_initial"] = actor_changes(c, initial)
        previous_wm = world_model(c, initial, read_checkpoint_metadata(initial))
        with np.load(output / "original-repeated.npz") as recorded:
            trajectory = (recorded["state"], recorded["action"], recorded["phase"], recorded["load"] > 0)
            report["same_native_trajectory_world_models"] = {
                "initial": phase_errors(previous_wm, *trajectory)[1],
                "current": phase_errors(wm, *trajectory)[1]}
    if references:
        for clip in clips:
            ref = Reference(output, clip, meta["layout"])
            if clip["video_id"].startswith("press"):
                fixture, spec = fixture_model(cfg, clip, ref, model)
                button = NativeMotionController(output, config, fixture, c.session)
                button.device = c.device
                row = measure(button, ref, clip, spec)
            else:
                row, _ = c.episode(ref, clip)
            report["reference"][clip["video_id"]] = row
        put_json(output / "results.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    evaluate(args.checkpoint.resolve(strict=True), args.output.resolve())
