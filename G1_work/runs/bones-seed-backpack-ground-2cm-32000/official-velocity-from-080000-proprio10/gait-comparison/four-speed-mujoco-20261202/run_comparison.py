"""在原生 MuJoCo 中运行两份末轮速度模型，保存连续四档走停的数据。"""
import csv
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace

import mujoco
import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator
import torch

OUT = Path(__file__).resolve().parent
WORK = next(p for p in OUT.parents if p.name == "G1_work")
sys.path.insert(0, str(WORK))
from deploy.play_official_comparison import SPEED_KEYS, STANDING_POSE, use_official_sources
use_official_sources()
from deploy.run_motion import MotionController, rotation
from evaluation.official_velocity_checkpoints import evaluation_config, stop_delay
from mjlab.scene import Scene
from supermimic.representations import GenCoordRepresentation
from supermimic.runners.run_config import load_runner_cfg
from supermimic.tasks.task_spec import build_actor_obs_td
from supermimic.runners.supermimic_runner import build_actor

GROUPS = ("gait-control", "gait-pose")
DT = 0.02
GEARS = [SPEED_KEYS[ord(k)] for k in "1234"]
PHASES = [("起始站立", 0., 100)]
for gear in GEARS:
    PHASES.extend([("行走", gear, 250), ("停止", 0., 200)])
COLS = ("time_s", "phase", "target_m_s", "forward_m_s", "lateral_m_s", "horizontal_m_s",
        "yaw_rad_s", "left_vertical_n", "right_vertical_n", "world_x_m", "world_y_m", "pelvis_z_m",
        "yaw_rad", "torso_tilt_deg", "feet_fore_aft_m")


def scene():
    cfg = evaluation_config(STANDING_POSE)
    model = Scene(cfg.scene, "cpu").compile()
    cfg.sim.mujoco.apply(model)
    feet = {}
    for i in range(model.ngeom):
        for side, name in enumerate(("left", "right")):
            if model.geom(i).name.startswith(f"robot/{name}_foot"):
                model.geom_friction[i, 0] = 1.
                feet[i] = side
    assert len(feet) == 14 and model.opt.timestep * cfg.decimation == DT
    assert np.isclose(model.body("robot/comp_Sol_bag_SLDASM_base_link").mass.item(), 4.1)
    config = json.loads((WORK / "artifacts/p7-backpack-iter-002048-aligned/deploy_config.json").read_text())
    config["encoder_bias_rad"] = [0.] * model.nu
    rows = config["control"]["joints"]
    for row in rows:
        joint = model.joint("robot/" + row["joint_name"])
        actuator = model.actuator(row["actuator_name"])
        assert (int(joint.qposadr[0]), int(joint.dofadr[0]), actuator.id, joint.id) == (
            row["qpos_index"], row["qvel_index"], row["actuator_ctrl_index"], model.actuator_trnid[actuator.id, 0])
    controller = MotionController(OUT, config, model, None)
    action_cfg = cfg.actions["joint_pos"]
    names = [row["joint_name"] for row in rows]
    scales = [next(val for key,val in action_cfg.scale.items() if re.fullmatch(key, name)) for name in names]
    np.testing.assert_allclose(controller.scale, scales, rtol=1e-6)
    np.testing.assert_allclose(controller.offset, model.key("init_state").qpos[controller.qpos], atol=1e-7)
    return model, controller, feet


def foot_forces(model, data, ground, feet):
    force = np.zeros(2)
    wrench = np.empty(6)
    for i, hit in enumerate(data.contact):
        a, b = map(int, hit.geom)
        if ground not in (a, b):
            continue
        side = feet.get(b if a == ground else a)
        if side is not None:
            mujoco.mj_contactForce(model, data, i, wrench)
            world_z = hit.frame.reshape(3, 3)[:, 2] @ wrench[:3]
            force[side] += world_z if a == ground else -world_z
    return force


def run_group(group, model, controller, feet):
    ckpt, = (OUT.parent / group / "logs").glob("*/*/checkpoints/step-010000")
    path = ckpt / "policy_velocity.onnx"
    meta = json.loads((ckpt / "metadata.json").read_text())
    cfg = load_runner_cfg({"runner_cfg": meta["runner"]})
    graph = onnx.load(path)
    properties = {p.key: p.value for p in graph.metadata_props}
    assert properties["run_path"] == cfg.run_name and cfg.run_name.endswith(group)
    assert meta["continuation_steps"] == cfg.max_iterations == 10000 and meta["initial_step"] == 145000
    assert properties["joint_names"].split(",") == controller.layout["joint_names"]
    assert properties["velocity_coordinates"] == "heading_xy_world_yaw"
    assert properties["observation_names"] == "projected_gravity,base_ang_vel,joint_pos,joint_vel,actions,command"
    assert cfg.history_length == 10 and cfg.velocity_history_encoder
    infer = ReferenceEvaluator(graph)
    wm = SimpleNamespace(representation=GenCoordRepresentation(model.nu, torch.tensor(controller.offset)),
                         num_actions=model.nu, num_goals=controller.layout["env_goal_dim"])
    original = build_actor(cfg, wm, "cpu").eval()
    original.load_state_dict(torch.load(ckpt / "actor.pt", weights_only=True, map_location="cpu"), strict=True)
    original.set_slot_mix({"velocity": 1.0})

    data = mujoco.MjData(model)
    with np.load(STANDING_POSE) as stance:
        data.qpos[:7] = np.r_[stance["root_pos_w"][0], stance["root_quat_w"][0]]
        data.qpos[controller.qpos] = stance["joint_pos"][0]
    mujoco.mj_forward(model, data)
    initial = data.qpos.copy()
    poses = [initial]
    history = np.tile(controller.sensor(data, rotation(data.qpos[3:7]), np.zeros(model.nu)), (cfg.history_length, 1))
    ground, torso = model.geom("terrain").id, model.body("robot/torso_link").id
    rows, parity = [], []
    fell = False
    for phase, (_, target, steps) in enumerate(PHASES):
        goal = np.asarray([target, 0., 0.], np.float32)
        for step in range(steps):
            term_history = [term.reshape(-1) for term in np.split(history, [3, 6, 35, 64], axis=1)]
            obs = np.concatenate([*term_history, goal])[None]
            action = infer.run(["actions"], {"obs": obs})[0][0]
            if step == 20:
                with torch.inference_mode():
                    check = original(build_actor_obs_td({"velocity": torch.from_numpy(goal[None])}, torch.from_numpy(history[None])))
                parity.append(float(np.abs(check.numpy()[0] - action).max()))
                np.testing.assert_allclose(action, check.numpy()[0], rtol=2e-5, atol=2e-5)
            assert action.shape == (model.nu,) and np.isfinite(action).all()
            data.ctrl[controller.ctrl] = controller.offset + controller.scale * action
            mujoco.mj_step(model, data, nstep=4)
            mujoco.mj_forward(model, data)
            assert np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()
            rot = rotation(data.qpos[3:7])
            history[:-1] = history[1:]
            history[-1] = controller.sensor(data, rot, action)
            heading = rot[:2, 0] / np.linalg.norm(rot[:2, 0])
            vx, vy = data.qvel[:2]
            yaw = np.arctan2(heading[1], heading[0])
            tilt = np.degrees(np.arccos(np.clip(data.xmat[torso, 8], -1., 1.)))
            both = foot_forces(model, data, ground, feet)
            separation = (data.xpos[controller.feet[0], :2] - data.xpos[controller.feet[1], :2]) @ heading
            rows.append([data.time, phase, target, heading @ [vx,vy], heading @ [vy,-vx],
                         np.hypot(vx,vy), (rot @ data.qvel[3:6])[2], *both, *data.qpos[:3], yaw, tilt, separation])
            poses.append(data.qpos.copy())
            if data.qpos[2] < 0.48 or tilt > 45.:
                fell = True
                break
        if fell:
            break
    trace = np.array(rows)
    with (OUT / f"{group}.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(COLS)
        writer.writerows(rows)
    np.savez_compressed(OUT / f"{group}-poses.npz", qpos=np.array(poses))
    result = {"model": str(path.relative_to(WORK)), "mean_speed_window_s": 2., "full_steps": len(rows),
              "fell": fell, "pytorch_export_max_action_difference": max(parity, default=None), "gears": []}
    pose = np.array(poses)
    for gear_id, target in enumerate(GEARS, 1):
        walk_phase = gear_id*2-1
        idx = np.flatnonzero(trace[:,1] == walk_phase)
        stop = np.flatnonzero(trace[:,1] == walk_phase+1)
        if len(idx) < 250 or len(stop) < 200:
            continue
        walk = trace[idx[-100:]]
        park = trace[stop]
        supported = park[:,7:9] > 1.
        settled = supported.all(1) & (park[:,5] < .05) & (np.abs(park[:,6]) < .1)
        settle_s = stop_delay(settled)
        pos_delta = pose[stop[-1]+1,:2] - pose[stop[0],:2]
        contacts = walk[:,7:9] > 1.
        transitions = np.sign(walk[:,14][np.abs(walk[:,14]) > .06])
        result["gears"].append(dict(target_m_s=target, forward_mean_m_s=walk[:,3].mean(),
            forward_mae_m_s=np.abs(walk[:,3] - target).mean(), lateral_mean_m_s=walk[:,4].mean(),
            left_right_lead_swaps=int(np.count_nonzero(np.diff(transitions))),
            single_support_percent=100.*(contacts[:,0] != contacts[:,1]).mean(),
            stop_confirmed_s=settle_s, stopped_at_end=bool(settled[-50:].all()),
            stop_last_second_horizontal_mean_m_s=park[-50:,5].mean(),
            stop_net_displacement_m=np.linalg.norm(pos_delta),
            stop_path_m=np.linalg.norm(np.diff(pose[stop[0]:stop[-1]+2,:2],axis=0),axis=1).sum()))
    result["net_heading_change_deg"] = float(np.degrees(np.unwrap(np.r_[np.arctan2(rotation(initial[3:7])[1,0],
                                                                                   rotation(initial[3:7])[0,0]),trace[:,12]])[-1]
                                                 - np.arctan2(rotation(initial[3:7])[1,0],rotation(initial[3:7])[0,0])))
    print(group, json.dumps(result, ensure_ascii=False), flush=True)
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    model, controller, feet = scene()
    results = [run_group(group, model, controller, feet) for group in GROUPS]
    assert np.array_equal(*(np.load(OUT / f"{g}-poses.npz")["qpos"][0] for g in GROUPS))
    info = {"engine": f"native MuJoCo {mujoco.__version__}", "model_runner":"ONNX ReferenceEvaluator (CPU)",
            "physics_dt_s": model.opt.timestep, "control_dt_s": DT,
            "starting_stance": str(STANDING_POSE.relative_to(WORK)),
            "phases": PHASES, "groups": results}
    (OUT / "metrics.json").write_text(json.dumps(info, indent=2, ensure_ascii=False, allow_nan=False)+"\n")
