"""Validate the registered backpack task with a local synthetic reference."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import mjlab  # noqa: F401 -- sets the EGL default before importing MuJoCo
import mujoco as mj
import numpy as np
import torch
from mjlab.scene import Scene
from mjlab.tasks.registry import load_env_cfg
from supermimic.scripts.train_utils import create_env, setup_device
from supermimic.tasks.env_cfgs import gencoord_env_cfg

from .backpack_task import DECIMATION, PHYSICS_DT, TASK_ID, register_backpack_task
from .check_environment import write_reference

BAG = "robot/comp_Sol_bag_SLDASM_base_link"
BAG_GEOM = "robot/backpack_collision"
TORSO = "robot/torso_link"
TERRAIN_LIFT = 0.10


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def joint_contract(env, stock):
    model = env.sim.mj_model
    robot = env.scene["robot"]
    action = env.action_manager.get_term("joint_pos")
    motion = env.command_manager.get_term("motion")
    assert model.nu == robot.num_joints == action.action_dim == 29
    assert (
        tuple(action.target_names)
        == robot.joint_names
        == tuple(motion.motion.fk.joint_names)
    )
    assert action.target_ids.tolist() == list(range(29))
    targets = {joint: act for act, joint in enumerate(model.actuator_trnid[:, 0])}
    stock_targets = {joint: act for act, joint in enumerate(stock.actuator_trnid[:, 0])}
    assert len(targets) == len(stock_targets) == 29
    rows = []
    for i, name in enumerate(action.target_names):
        full_name = f"robot/{name}"
        joint = model.joint(full_name).id
        stock_joint = stock.joint(full_name).id
        actuator = targets[joint]
        stock_actuator = stock_targets[stock_joint]
        dof = int(model.jnt_dofadr[joint])
        stock_dof = int(stock.jnt_dofadr[stock_joint])
        assert model.jnt_type[joint] == mj.mjtJoint.mjJNT_HINGE
        assert model.jnt_limited[joint] and model.actuator_forcelimited[actuator]
        assert not model.actuator_ctrllimited[actuator] and action.cfg.clip is None
        assert model.actuator_trntype[actuator] == mj.mjtTrn.mjTRN_JOINT
        assert model.actuator(actuator).name == full_name
        assert model.actuator_gear[actuator].tolist() == [1, 0, 0, 0, 0, 0]
        for field, index, stock_index in (
            ("jnt_axis", joint, stock_joint),
            ("jnt_range", joint, stock_joint),
            ("dof_armature", dof, stock_dof),
            ("dof_damping", dof, stock_dof),
            ("dof_frictionloss", dof, stock_dof),
            ("actuator_gainprm", actuator, stock_actuator),
            ("actuator_biasprm", actuator, stock_actuator),
            ("actuator_forcerange", actuator, stock_actuator),
        ):
            np.testing.assert_allclose(
                getattr(model, field)[index], getattr(stock, field)[stock_index]
            )
        kp = model.actuator_gainprm[actuator, 0]
        limit = model.actuator_forcerange[actuator]
        scale = action.scale[0, i].item()
        assert np.isclose(scale, limit[1] / (4 * kp))
        rows.append(
            {
                "action_index": i,
                "joint_name": name,
                "axis_body_frame": model.jnt_axis[joint].tolist(),
                "qpos_index": int(model.jnt_qposadr[joint]),
                "qvel_index": dof,
                "joint_limit_rad": model.jnt_range[joint].tolist(),
                "soft_joint_limit_rad": robot.data.soft_joint_pos_limits[0, i].tolist(),
                "armature_kg_m2": float(model.dof_armature[dof]),
                "joint_damping_nm_s_per_rad": float(model.dof_damping[dof]),
                "joint_frictionloss_nm": float(model.dof_frictionloss[dof]),
                "actuator_name": model.actuator(actuator).name,
                "actuator_ctrl_index": actuator,
                "kp_nm_per_rad": float(kp),
                "kd_nm_s_per_rad": float(-model.actuator_biasprm[actuator, 2]),
                "torque_limit_nm": limit.tolist(),
                "action_scale_rad": scale,
                "nominal_action_offset_rad": action.offset[0, i].item(),
            }
        )
    return rows


def payload_contract(env, stock):
    model = env.sim.mj_model
    bag = model.body(BAG).id
    torso = model.body(TORSO).id
    box = model.geom(BAG_GEOM).id
    assert (
        model.body_parentid[bag] == torso
        and model.body_weldid[bag] == model.body_weldid[torso]
    )
    assert model.body_jntnum[bag] == 0 and model.geom_bodyid[box] == bag
    assert model.geom_type[box] == mj.mjtGeom.mjGEOM_BOX
    assert model.geom_contype[box] == model.geom_conaffinity[box] == 1
    assert np.isclose(model.body_mass[bag], 4.1)
    assert np.isclose(model.body_mass.sum() - stock.body_mass.sum(), 4.1)
    np.testing.assert_allclose(model.body_pos[bag], [-0.07, 0, 0.13])
    np.testing.assert_allclose(model.body_quat[bag], [0.5, 0.5, -0.5, -0.5])
    np.testing.assert_allclose(
        model.body_ipos[bag], [-0.0004141, 0.0347971, -0.0094177]
    )
    assert np.all(model.body_inertia[bag] > 0)
    warp_model = env.sim.wp_model
    gpu_mass = float(warp_model.body_mass.numpy()[0, bag])
    gpu_inertia = warp_model.body_inertia.numpy()[0, bag]
    np.testing.assert_allclose(gpu_mass, model.body_mass[bag])
    np.testing.assert_allclose(gpu_inertia, model.body_inertia[bag])
    return {
        "body": BAG,
        "parent": TORSO,
        "mass_kg": float(model.body_mass[bag]),
        "warp_mass_kg": gpu_mass,
        "warp_principal_inertia_kg_m2": gpu_inertia.tolist(),
        "stock_mass_kg": float(stock.body_mass.sum()),
        "total_mass_kg": float(model.body_mass.sum()),
        "parent_position_m": model.body_pos[bag].tolist(),
        "parent_quaternion_wxyz": model.body_quat[bag].tolist(),
        "inertial_position_m": model.body_ipos[bag].tolist(),
        "principal_inertia_kg_m2": model.body_inertia[bag].tolist(),
        "inertia_quaternion_wxyz": model.body_iquat[bag].tolist(),
        "collision_local_position_m": model.geom_pos[box].tolist(),
        "collision_half_extents_m": model.geom_size[box].tolist(),
        "collision_contype": int(model.geom_contype[box]),
        "collision_conaffinity": int(model.geom_conaffinity[box]),
    }


def check_fk(env, data, original_cfg):
    model = env.sim.mj_model
    command = env.command_manager.get_term("motion")
    names = command.cfg.body_names
    assert names == original_cfg.commands["motion"].body_names
    assert (
        names[command.motion_anchor_body_index]
        == command.cfg.anchor_body_name
        == "pelvis"
    )
    body_ids = [model.body(f"robot/{name}").id for name in names]
    positions, rotations, *_ = command.motion.body_state(
        torch.zeros(1, dtype=torch.long, device=env.device)
    )
    fk_pos = positions[0].cpu().numpy()
    fk_quat = rotations[0].cpu().numpy()
    pos_error = float(np.max(np.abs(fk_pos - data.xpos[body_ids])))
    quat_error = float(
        np.max(
            np.minimum(
                np.max(np.abs(fk_quat - data.xquat[body_ids]), axis=-1),
                np.max(np.abs(fk_quat + data.xquat[body_ids]), axis=-1),
            )
        )
    )
    assert pos_error < 2e-6 and quat_error < 2e-6
    return {
        "anchor": "pelvis",
        "body_names_ordered": names,
        "compiled_mujoco_body_ids": body_ids,
        "fk_max_abs_position_error_m": pos_error,
        "fk_max_abs_quaternion_component_error": quat_error,
    }


def contacts(env):
    data = env.sim.wp_data
    n = int(data.nacon.numpy()[0])
    assert n <= data.contact.geom.shape[0], n
    return [
        (int(g1), int(g2), float(dist))
        for (g1, g2), dist in zip(
            data.contact.geom.numpy()[:n], data.contact.dist.numpy()[:n], strict=True
        )
    ]


def seed_state(env, pose):
    env.sim.reset()
    env.scene.reset()
    env.sim.data.qpos[:] = torch.as_tensor(pose, device=env.device)
    env.sim.data.qvel.zero_()
    env.sim.forward()


def drive(env, action, substeps):
    env.action_manager.process_action(action)
    for _ in range(substeps):
        env.action_manager.apply_action()
        env.scene.write_data_to_sim()
        env.sim.step()
        env.scene.update(dt=env.physics_dt)
    assert torch.isfinite(env.sim.data.qpos.clone()).all()
    assert torch.isfinite(env.sim.data.qvel.clone()).all()


def check_collisions(env, data):
    model = env.sim.mj_model
    bag = model.geom(BAG_GEOM).id
    torso = model.geom("robot/torso_collision").id
    neutral = data.qpos.copy()
    torso_gap = float(mj.mj_geomDistance(model, data, bag, torso, 1.0, None))
    # A collision proxy intersects its own welded torso at the mounting interface.
    # Other active robot geometries must clear the proxy in the nominal pose.
    clearance = min(
        (float(mj.mj_geomDistance(model, data, bag, g, 1.0, None)), model.geom(g).name)
        for g in range(model.ngeom)
        if g not in (bag, torso)
        and model.geom(g).name.startswith("robot/")
        and model.geom_contype[g]
    )
    assert clearance[0] > 0.0, clearance
    seed_state(env, neutral)
    assert not any(bag in (g1, g2) for g1, g2, _ in contacts(env))
    arm_hits = {}
    for side, roll in (("left", -0.10), ("right", 0.10)):
        pose = neutral.copy()
        joint = model.joint(f"robot/{side}_shoulder_roll_joint").id
        pose[model.jnt_qposadr[joint]] = roll
        seed_state(env, pose)
        hits = {
            model.geom(g2 if g1 == bag else g1).name: dist
            for g1, g2, dist in contacts(env)
            if bag in (g1, g2) and dist < 0.0
        }
        assert any(name.startswith(f"robot/{side}_") for name in hits), (side, hits)
        assert set(hits) <= {
            f"robot/{side}_shoulder_yaw_collision",
            f"robot/{side}_elbow_yaw_collision",
        }, hits
        arm_hits[side] = {"shoulder_roll_rad": roll, "warp_contact_distance_m": hits}
    return {
        "welded_torso_collision_proxy_distance_m": torso_gap,
        "minimum_other_robot_collision_clearance_m": clearance[0],
        "nearest_other_robot_collision_geom": clearance[1],
        "arm_contact_probe": arm_hits,
    }


def check_landing(env, lifted_pose):
    model = env.sim.mj_model
    ground = next(
        g for g in range(model.ngeom) if model.geom_type[g] == mj.mjtGeom.mjGEOM_PLANE
    )
    seed_state(env, lifted_pose)
    assert not any(ground in (g1, g2) for g1, g2, _ in contacts(env))
    ctrl = torch.zeros(1, 29, device=env.device)
    feet = set()
    first_step = None
    deepest = 0.0
    for step in range(1, 66):
        drive(env, ctrl, 1)
        for g1, g2, dist in contacts(env):
            if ground not in (g1, g2) or dist >= 0.0:
                continue
            name = model.geom(g2 if g1 == ground else g1).name
            assert name.startswith(("robot/left_foot", "robot/right_foot")), (
                step,
                name,
                dist,
            )
            feet.add(name)
            first_step = first_step or step
            deepest = min(deepest, dist)
    assert any(name.startswith("robot/left_") for name in feet)
    assert any(name.startswith("robot/right_") for name in feet)
    assert deepest > -0.025, deepest
    return {
        "lift_m": TERRAIN_LIFT,
        "steps": step,
        "first_foot_contact_substep": first_step,
        "foot_contact_geoms": sorted(feet),
        "min_foot_ground_distance_m": deepest,
        "final_pelvis_height_m": env.sim.data.qpos[0, 2].item(),
    }


def check_directions(env, lifted_pose, rows):
    action = env.action_manager.get_term("joint_pos")
    robot = env.scene["robot"]
    bias = robot.data.encoder_bias[0, action.target_ids]
    ctrl_ids = [row["actuator_ctrl_index"] for row in rows]
    for row in rows:
        channel = row["action_index"]
        results = []
        for sign in (-1.0, 1.0):
            seed_state(env, lifted_pose)
            pulse = torch.zeros(1, len(rows), device=env.device)
            pulse[0, channel] = sign * 0.2
            drive(env, pulse, DECIMATION)
            expected = action.offset[0] + pulse[0] * action.scale[0] - bias
            torch.testing.assert_close(env.sim.data.ctrl[0, ctrl_ids].clone(), expected)
            results.append(env.sim.data.qpos[0, row["qpos_index"]].item())
        response = results[1] - results[0]
        assert response > 1e-6, (row["joint_name"], response)
        row["positive_minus_negative_position_after_one_policy_step_rad"] = response


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot-xml", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=False)
    robot_xml = args.robot_xml.resolve(strict=True)

    device = setup_device("cuda:0")
    assert torch.cuda.is_available()
    register_backpack_task(robot_xml)
    cfg = load_env_cfg(TASK_ID)
    play_cfg = load_env_cfg(TASK_ID, play=True)
    assert (
        play_cfg.scene.entities["robot"].spec_fn().body(BAG.split("/")[-1]) is not None
    )
    cfg.seed = 42
    original = gencoord_env_cfg()
    stock = Scene(original.scene, device="cpu").compile()
    reference = run_dir / "synthetic-backpack-g1.npz"
    write_reference(cfg, reference)
    motion = cfg.commands["motion"]
    motion.motion_file = str(reference)
    motion.sampling_mode = "start"
    wrapper = create_env(cfg, num_envs=1, device=device)
    env = wrapper.unwrapped
    try:
        model = env.sim.mj_model
        assert env.sim.step_graph is not None
        assert not model.opt.disableflags & (
            mj.mjtDisableBit.mjDSBL_CONTACT
            | mj.mjtDisableBit.mjDSBL_GRAVITY
            | mj.mjtDisableBit.mjDSBL_CONSTRAINT
        )
        np.testing.assert_allclose(model.opt.gravity, [0, 0, -9.81])
        assert np.isclose(env.physics_dt, PHYSICS_DT)
        assert env.cfg.decimation == DECIMATION and np.isclose(env.step_dt, 0.02)
        data = mj.MjData(model)
        mj.mj_resetDataKeyframe(model, data, model.key("init_state").id)
        mj.mj_forward(model, data)

        rows = joint_contract(env, stock)
        loaded = payload_contract(env, stock)
        fk = check_fk(env, data, original)
        print("Registered environment reset and step", flush=True)
        observations, _ = wrapper.reset()
        assert observations["full_state"].shape == (1, 71)
        assert observations["actor"].shape == (1, 93)
        observations, reward, *_ = wrapper.step(torch.zeros(1, 29, device=device))
        assert torch.isfinite(reward).all() and all(
            torch.isfinite(t).all() for t in observations.values()
        )
        print("Neutral clearance and arm contact", flush=True)
        clearances = check_collisions(env, data)
        lifted = data.qpos.copy()
        lifted[2] += TERRAIN_LIFT
        print("Normal-gravity foot landing", flush=True)
        landing = check_landing(env, lifted)
        print("Bidirectional pulses across 29 channels", flush=True)
        check_directions(env, lifted, rows)
        report = {
            "schema_version": 1,
            "task": TASK_ID,
            "scene": "registered GenCoord tracking scene with explicit backpack robot MJCF",
            "asset": {
                "path_from_asset_root": "xmls/g1.xml",
                "xml_sha256": sha256(robot_xml),
                "backpack_mesh_sha256": sha256(
                    robot_xml.parent / "assets/backpack_base_link_simplified.STL"
                ),
            },
            "gpu": torch.cuda.get_device_name(),
            "physics_dt_s": env.physics_dt,
            "decimation": env.cfg.decimation,
            "policy_dt_s": env.step_dt,
            "gravity_m_s2": model.opt.gravity.tolist(),
            "position_target_formula": "nominal_offset + raw_action * action_scale - encoder_bias",
            "joint_velocity_limit": None,
            "raw_action_clip": None,
            "observation_widths": {
                name: tensor.shape[-1] for name, tensor in observations.items()
            },
            "payload": loaded,
            "tracking": fk,
            "collision_checks": clearances,
            "landing": landing,
            "joints": rows,
        }
        output = run_dir / "backpack_control_contract.json"
        output.write_text(json.dumps(report, indent=2) + "\n")
        print(f"P2 runtime checks passed. Report: {output}", flush=True)
    finally:
        wrapper.close()


if __name__ == "__main__":
    main()
