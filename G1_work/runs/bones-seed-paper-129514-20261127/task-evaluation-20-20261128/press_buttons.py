"""Test whether saved policies push and release a simulated spring-loaded button."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np
import torch
from mjlab.scene import Scene

from deploy.native_actor import NativeMotionController
from deploy.run_motion import Reference
from evaluate import OUTPUT, ROUNDS, TRAIN
from training.fs2_capacity import read_checkpoint_metadata
from training.p4_config import ROOT, make_env_cfg, put_json


PAD_RADIUS = 0.030
PAD_HALF_THICKNESS = 0.005
TRAVEL = 0.020
TRIGGER = 0.006
RELEASE = 0.002
PROBE_STROKE = 0.010
SCENARIOS = ("neutral_button press", "high_button_push", "mid_low_button_under_push",
             "street_waiting_at_crossroad_button_press_sequence")


def button_pose(model, reference, clip):
    data = mujoco.MjData(model)
    hands = [model.geom(f"robot/{side}_hand_collision").id for side in ("left", "right")]
    palms = [model.site(f"robot/{side}_palm").id for side in ("left", "right")]
    palm_positions, centers, axes = [], [], []
    for pose in reference.pose:
        data.qpos[:] = pose
        mujoco.mj_kinematics(model, data)
        palm_positions.append(data.site_xpos[palms].copy())
        centers.append(data.geom_xpos[hands].copy())
        axes.append(data.geom_xmat[hands].reshape(2, 3, 3)[:, :, 2].copy())
    palm_positions, centers, axes = map(np.asarray, (palm_positions, centers, axes))
    local = np.einsum("tsi,tij->tsj", palm_positions - reference.pose[:, None, :3], reference.rotations)
    reach = np.linalg.norm(local - local[0], axis=2)
    peak, side = np.unravel_index(int(reach.argmax()), reach.shape)
    assert peak >= 10, clip["clip_id"]
    toward_peak = palm_positions[peak, side] - palm_positions[:peak, side]
    approaching = np.flatnonzero(np.linalg.norm(toward_peak, axis=1) >= 0.04)
    assert approaching.size, clip["clip_id"]
    approach = toward_peak[approaching[-1]]
    direction = approach / np.linalg.norm(approach)
    hand_radius, hand_half_length = model.geom_size[hands[side], :2]
    far_end = centers[peak, side] + np.sign(direction @ axes[peak, side]) * hand_half_length * axes[peak, side]
    face = far_end + (hand_radius - PROBE_STROKE) * direction
    return int(peak), ("left", "right")[side], face, direction


def fixture_model(cfg, clip, reference, base_model):
    peak, hand, face, direction = button_pose(base_model, reference, clip)

    def add_pad(spec):
        center = face + PAD_HALF_THICKNESS * direction
        body = spec.worldbody.add_body(name="test_button", pos=center, gravcomp=1.0)
        body.add_joint(name="test_button_travel", type=mujoco.mjtJoint.mjJNT_SLIDE,
                       axis=direction, limited=True, range=[0, TRAVEL], stiffness=350.0, damping=5.0)
        body.add_geom(name="test_button_pad", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                      size=[PAD_RADIUS, PAD_HALF_THICKNESS, 0], zaxis=direction, mass=0.045,
                      contype=1, conaffinity=1, friction=[0.6, 0.005, 0.0001])
        for key in spec.keys:
            key.qpos = [*key.qpos, 0.0]

    cfg.scene.spec_fn = add_pad
    model = Scene(cfg.scene, "cpu").compile()
    cfg.sim.mujoco.apply(model)
    for i in range(model.ngeom):
        if model.geom(i).name.startswith(("robot/left_foot", "robot/right_foot")):
            model.geom_friction[i, 0] = 1.0
    pad_index = model.geom("test_button_pad").id
    hand_index = model.geom(f"robot/{hand}_hand_collision").id
    slider_index = model.joint("test_button_travel").qposadr.item()
    data = mujoco.MjData(model)

    def signed_distance(frame):
        data.qpos[:36] = reference.pose[frame]
        mujoco.mj_kinematics(model, data)
        return float(mujoco.mj_geomDistance(model, data, pad_index, hand_index, 2.0, None))

    initial_distance, peak_distance = signed_distance(0), signed_distance(peak)
    assert initial_distance > 0.01 and peak_distance <= -TRIGGER + 1e-4, (
        clip["clip_id"], initial_distance, peak_distance
    )
    return model, {
        "clip_id": clip["clip_id"], "scenario": clip["scenario"], "hand": hand,
        "peak_reference_frame": peak, "face_center_m": face.tolist(), "direction": direction.tolist(),
        "reference_initial_gap_m": initial_distance, "reference_peak_gap_m": peak_distance,
        "pad_index": pad_index, "hand_index": hand_index, "slider_index": slider_index,
    }


def controller_config(metadata, model, clips):
    cfg, layout = metadata["config"], metadata["layout"]
    control = json.loads((ROOT / cfg["control_manifest"]).read_text())
    names = [row["joint_name"] for row in control["joints"]]
    assert names == layout["joint_names"]
    soft_factor = metadata["env"]["scene"]["entities"]["robot"]["articulation"]["soft_joint_pos_limit_factor"]
    initial = model.key("init_state").qpos
    positions = []
    for row in control["joints"]:
        j = model.joint(f'robot/{row["joint_name"]}')
        a = model.actuator(row["actuator_name"])
        assert (j.qposadr.item(), j.dofadr.item(), a.id) == (
            row["qpos_index"], row["qvel_index"], row["actuator_ctrl_index"],
        )
        assert model.actuator_trnid[a.id, 0] == j.id
        lower, upper = model.jnt_range[j.id]
        center, extent = (lower + upper) / 2, (upper - lower) * soft_factor / 2
        row["soft_joint_limit_rad"] = [center - extent, center + extent]
        positions.append(float(initial[j.qposadr.item()]))
    np.testing.assert_allclose(positions, layout["action_offset"], atol=2e-7, rtol=0.0)
    return {
        "layout": layout, "control": control, "encoder_bias_rad": [0.0] * len(names),
        "default_joint_position_rad": positions, "default_joint_velocity_rad_s": [0.0] * len(names),
        "termination": {name: metadata["env"]["terminations"][name]["params"]["threshold"]
                        for name in ("anchor_pos", "anchor_ori")},
        "protocol": {"seed": cfg["seed"], "protocol": "nominal-button-press",
                     "episode_limit_s": (max(clip["frames"] for clip in clips) + 1) * layout["policy_dt_s"],
                     "torque_saturation_fraction_of_limit": 0.99},
    }


def measure(controller, reference, clip, fixture, *, on_state=None):
    sampled = []
    model, pad, hand = controller.model, fixture["pad_index"], fixture["hand_index"]
    slider = fixture["slider_index"]

    def observe(data, step, _reference_frame, _action, _flags):
        hand_force, unintended = 0.0, 0
        force = np.empty(6)
        for index in range(data.ncon):
            first, second = map(int, data.contact[index].geom)
            if pad not in (first, second):
                continue
            other = second if first == pad else first
            # Exclude proximities that produce no actual constraint force.
            mujoco.mj_contactForce(model, data, index, force)
            if abs(force[0]) <= 1e-3:
                continue
            if other == hand:
                hand_force += abs(force[0])
            else:
                unintended += 1
        sampled.append((step, float(data.qpos[slider]), hand_force, unintended))
        if on_state is not None:
            on_state(data, step, _reference_frame, _action, _flags)

    row, poses = controller.episode(reference, clip, on_state=observe)
    active = [travel >= TRIGGER and force > 0.0 for _, travel, force, _ in sampled]
    trigger_steps = [step for (step, _, _, _), before, after in zip(sampled[1:], active, active[1:]) if before and after]
    released = (bool(trigger_steps) and len(sampled) >= 5 and sampled[-5][0] > trigger_steps[-1]
                and all(abs(travel) <= RELEASE and force == 0.0 for _, travel, force, _ in sampled[-5:]))
    unintended = sum(int(wrong > 0) for _, _, _, wrong in sampled)
    return {
        "clip_id": clip["clip_id"], "scenario": clip["scenario"], "frames": clip["frames"],
        "steps": row["steps"], "complete": row["complete"], "termination": row["termination"],
        "trigger": bool(trigger_steps), "first_trigger_step": trigger_steps[0] if trigger_steps else None,
        "released": released, "unintended_contact_steps": unintended,
        "success": row["complete"] and bool(trigger_steps) and released and unintended == 0,
        "max_press_m": max((travel for _, travel, force, _ in sampled if force > 0), default=0.0),
        "max_intended_hand_force_n": max(force for _, _, force, _ in sampled),
        "end_pelvis_speed_m_s": float(np.linalg.norm(np.diff(poses[-26:, :2], axis=0), axis=1).mean() / .02),
    }


def evaluate(rounds, output, mirrored=False):
    torch.set_num_threads(2)
    output.mkdir(exist_ok=True)
    def checkpoint(round_number):
        return TRAIN / f"checkpoints/iter-{round_number-1:06d}"

    metadata = read_checkpoint_metadata(checkpoint(rounds[0]))
    clips = json.loads((OUTPUT / "tracking/clips.json").read_text())
    selected = [next(row for row in clips if row["scenario"] == group and row["is_mirror"] == mirrored)
                for group in SCENARIOS]
    cfg = make_env_cfg(metadata["config"], selected)
    base = Scene(cfg.scene, "cpu").compile()
    assert (base.nq, base.nv, base.nu) == (36, 35, 29)
    config = controller_config(metadata, base, selected)
    selected = [dict(row, file=row["path"]) for row in selected]
    references = [Reference(Path("/"), clip, metadata["layout"]) for clip in selected]
    fixtures = [fixture_model(cfg, clip, ref, base) for clip, ref in zip(selected, references, strict=True)]
    put_json(output / "fixtures.json", {"pads": [f for _, f in fixtures], "radius_m": PAD_RADIUS,
                                        "max_travel_m": TRAVEL, "trigger_m": TRIGGER, "release_m": RELEASE,
                                        "trigger_steps": 2, "release_steps": 5, "stiffness_n_m": 350.0,
                                        "foot_friction": 1.0, "fixture_height_source": "reference hand pose",
                                        "physics": "native MuJoCo, fixed nominal model"})
    for round_number in rounds:
        path = output / f"round-{round_number:06d}.json"
        if path.exists():
            continue
        started = perf_counter()
        first = NativeMotionController.from_checkpoint(
            OUTPUT, config, fixtures[0][0], checkpoint(round_number), metadata["config"]["device"]
        )
        results = []
        for clip, reference, (model, fixture) in zip(selected, references, fixtures, strict=True):
            controller = NativeMotionController(OUTPUT, config, model, first.session)
            controller.device = first.device
            results.append(measure(controller, reference, clip, fixture))
        put_json(path, {"round": round_number, "clips": results, "seconds": perf_counter() - started,
                        "success": sum(row["success"] for row in results),
                        "triggers": sum(row["trigger"] for row in results), "parity": first.parity})
        print(round_number, [(r["scenario"], r["success"], round(r["max_press_m"] * 1000, 2)) for r in results],
              f"{perf_counter() - started:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, nargs="+", default=ROUNDS)
    parser.add_argument("--output", type=Path, default=OUTPUT / "button-press")
    parser.add_argument("--mirrored", action="store_true")
    args = parser.parse_args()
    evaluate(args.rounds, args.output, args.mirrored)
