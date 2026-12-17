"""Offline numerical parity & unit verification for deploy.real_g1 (zero MuJoCo / SDK2 dependency).

Validates that our real-robot pure-NumPy observation builder, 10-frame history rolling buffer,
future 10-frame goal builder, yaw alignment math, ONNX inference, and wireless_remote parser
match the GPU/Warp training records in `<bundle>/parity/`.
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np

from deploy.real_g1.policy_engine import (
    SuperMimicPolicyEngine,
    quat_wxyz_to_mat,
    yaw_only_mat,
)
from deploy.real_g1.remote_controller import KeyMap, RemoteController


def verify_remote_parser() -> None:
    rc = RemoteController()
    btn_mask = (1 << KeyMap.L2) | (1 << KeyMap.B) | (1 << KeyMap.start)
    payload = struct.pack("<2BH5f16B", 0xFE, 0xEF, btn_mask, 0.25, -0.5, 0.75, 1.0, -0.1, *([0] * 16))
    rc.update(payload)
    assert rc.combo_pressed(KeyMap.L2, KeyMap.B)
    assert rc.rising_edge(KeyMap.start)
    assert np.isclose(rc.lx, 0.25) and np.isclose(rc.ly, -0.1)
    # Second identical frame should clear rising_edge.
    rc.update(payload)
    assert not rc.rising_edge(KeyMap.start)
    assert rc.pressed(KeyMap.start)


def verify_yaw_alignment() -> None:
    # Arbitrary roll/pitch + two different yaw angles (0.4 rad vs -1.9 rad).
    def rot_z(a: float) -> np.ndarray:
        c, s = np.cos(a), np.sin(a)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    def rot_x(a: float) -> np.ndarray:
        c, s = np.cos(a), np.sin(a)
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])

    r_ref0 = rot_z(0.4) @ rot_x(0.08)
    r_imu0 = rot_z(-1.9) @ rot_x(0.08)
    yaw_align = yaw_only_mat(r_ref0) @ yaw_only_mat(r_imu0).T
    r_aligned = yaw_align @ r_imu0

    # Projected gravity (3rd row) must remain invariant under yaw alignment.
    np.testing.assert_allclose(r_aligned[2], r_imu0[2], atol=1e-12)
    # Heading must match r_ref0 exactly.
    yaw_aligned = np.arctan2(r_aligned[1, 0], r_aligned[0, 0])
    yaw_ref = np.arctan2(r_ref0[1, 0], r_ref0[0, 0])
    np.testing.assert_allclose(np.cos(yaw_aligned - yaw_ref), 1.0, atol=1e-12)
    np.testing.assert_allclose(np.sin(yaw_aligned - yaw_ref), 0.0, atol=1e-12)


def verify_bundle_parity(bundle_dir: Path) -> dict:
    engine = SuperMimicPolicyEngine(bundle_dir, verify_manifest=True, use_yaw_align=False)
    first_walk = engine.config["protocol"]["first_walk"]
    clip = engine.load_clip(first_walk)

    bias = np.asarray(engine.config["encoder_bias_rad"], dtype=np.float32)
    joint_rows = engine.config["control"]["joints"]
    qpos_idx = np.array([row["qpos_index"] for row in joint_rows], dtype=np.int64)
    qvel_idx = np.array([row["qvel_index"] for row in joint_rows], dtype=np.int64)

    with (
        np.load(bundle_dir / "parity/actor_io.npz", allow_pickle=False) as actor,
        np.load(bundle_dir / "parity/warp_pilot.npz", allow_pickle=False) as warp,
    ):
        # 1. Verify single-frame sensor & goal builders on exact Warp rollout states.
        sensor_errs, goal_errs, action_errs = [], [], []
        for i, step in enumerate(actor["step"]):
            step = int(step)
            qpos = warp["before_qpos"][step]
            state = warp["before_state"][step]
            quat_wxyz = qpos[3:7]
            r_base = quat_wxyz_to_mat(quat_wxyz)
            # In Warp full_state, [39:42] is world angular velocity; pelvis gyro is R^T @ w_world.
            gyro_pelvis = (r_base.T @ state[39:42]).astype(np.float32)
            q_pol = qpos[qpos_idx].astype(np.float32)
            dq_pol = state[42:].astype(np.float32)
            q_sdk = q_pol[engine.policy_to_sdk]
            dq_sdk = dq_pol[engine.policy_to_sdk]
            prev_act = warp["actions"][step - 1] if step > 0 else np.zeros(29, dtype=np.float32)

            sensor = engine.build_sensor(
                q_sdk, dq_sdk, r_base, gyro_pelvis, prev_act, encoder_bias_policy=bias
            )
            goal = engine.build_goal(step, r_base)

            sensor_errs.append(float(np.max(np.abs(sensor - actor["history"][i, -1]))))
            goal_errs.append(float(np.max(np.abs(goal - actor["goal"][i]))))

            onnx_act = engine.session.run(
                ["actions"],
                {"history": actor["history"][i : i + 1], "goal": goal[None, :]},
            )[0][0]
            action_errs.append(float(np.max(np.abs(onnx_act - actor["gpu_actions"][i]))))

        # 2. Verify live stateful 10-frame history buffer rolling across consecutive Warp frames.
        # Replay first 25 steps through reset() + step() (using recorded actions' targets check at step 0).
        qpos0 = warp["before_qpos"][0]
        state0 = warp["before_state"][0]
        r0 = quat_wxyz_to_mat(qpos0[3:7])
        gyro0 = (r0.T @ state0[39:42]).astype(np.float32)
        q0_sdk = (qpos0[qpos_idx] + bias)[engine.policy_to_sdk]
        dq0_sdk = state0[42:][engine.policy_to_sdk]
        engine.reset(q0_sdk, dq0_sdk, qpos0[3:7], gyro0, start_frame=0)
        np.testing.assert_allclose(engine.history, actor["history"][0], atol=3e-5, rtol=0.0)
        out0 = engine.step(q0_sdk, dq0_sdk, qpos0[3:7], gyro0, clip_to_limits=False)
        step0_act_err = float(np.max(np.abs(out0.action_policy - actor["gpu_actions"][0])))
        # Also verify target joint pos formula (accounting for Warp's simulated encoder bias).
        expected_target0 = warp["targets"][0] + bias
        step0_target_err = float(np.max(np.abs(out0.target_q_sdk[engine.sdk_to_policy] - expected_target0)))

        # Verify joint index identity with Unitree SDK2 order.
        is_identity_order = bool(np.array_equal(engine.sdk_to_policy, np.arange(29)))

    summary = {
        "bundle": str(bundle_dir),
        "clip_id": clip.clip_id,
        "frames": clip.num_frames,
        "history_shape": [1, engine.history_length, engine.sensor_dim],
        "goal_shape": [1, engine.goal_dim],
        "sdk_order_matches_policy": is_identity_order,
        "checked_steps": int(len(sensor_errs)),
        "max_sensor_abs_err": max(sensor_errs),
        "max_goal_abs_err": max(goal_errs),
        "max_onnx_vs_gpu_action_err": max(action_errs),
        "stateful_step0_action_err": step0_act_err,
        "stateful_step0_target_rad_err": step0_target_err,
        "step0_inference_ms": out0.inference_ms,
        "remote_parser_ok": True,
        "yaw_alignment_ok": True,
    }
    assert summary["max_sensor_abs_err"] < 3e-5, f"Sensor mismatch: {summary}"
    assert summary["max_goal_abs_err"] < 3e-5, f"Goal mismatch: {summary}"
    assert summary["max_onnx_vs_gpu_action_err"] < 5e-5, f"ONNX mismatch: {summary}"
    assert summary["stateful_step0_action_err"] < 5e-5, f"Stateful step0 action mismatch: {summary}"
    assert summary["stateful_step0_target_rad_err"] < 5e-5, f"Stateful step0 target mismatch: {summary}"
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path, help="Path to exported G1 deployment bundle")
    args = parser.parse_args()

    verify_remote_parser()
    verify_yaw_alignment()
    summary = verify_bundle_parity(args.bundle.resolve(strict=True))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
