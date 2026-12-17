"""从本机训练资产和一份锁定站立记录生成机上站立包。"""

import argparse
import json
from pathlib import Path

from mjlab.scene import Scene
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from deploy.run_motion import MotionController
from training.backpack_task import backpack_env_cfg

from .geometry import FootGeometry
from .observe_robot import HERE, NAMES
from .simulate import (
    CHECKPOINT,
    NEUTRAL,
    ROOT,
    TRANSFER_SECONDS,
    TRANSITION_SECONDS,
    initialize,
    leg_joint_indices,
    standing_reference,
)


def export_geometry(c, feet, data):
    model = c.model
    legs = leg_joint_indices(c.layout).reshape(2, 6)
    joints = np.array(
        [model.joint("robot/" + NAMES[i]).id for i in legs.ravel()]
    ).reshape(2, 6)
    bodies = model.jnt_bodyid[joints]
    np.testing.assert_array_equal(model.body_parentid[bodies[:, 0]], c.anchor)
    np.testing.assert_array_equal(model.body_parentid[bodies[:, 1:]], bodies[:, :-1])
    np.testing.assert_array_equal(model.site_bodyid[feet], bodies[:, -1])
    np.testing.assert_allclose(model.jnt_pos[joints], 0, atol=1e-10)
    geometry = dict(
        leg_index=legs,
        leg_body_position=model.body_pos[bodies],
        leg_axis=model.jnt_axis[joints],
        leg_body_rotation=Rotation.from_quat(
            model.body_quat[bodies].reshape(-1, 4), scalar_first=True
        )
        .as_matrix()
        .reshape(2, 6, 3, 3),
        leg_q0=model.qpos0[model.jnt_qposadr[joints]],
        foot_site_position=model.site_pos[feet],
    )
    base = Rotation.from_quat(data.qpos[3:7], scalar_first=True).as_matrix()
    separation, jacobian = FootGeometry(geometry).separation(data.qpos[c.qpos], base)
    np.testing.assert_allclose(
        separation, data.site_xpos[feet[0]] - data.site_xpos[feet[1]], atol=1e-8
    )
    left, right = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, left, None, feet[0])
    mujoco.mj_jacSite(model, data, right, None, feet[1])
    np.testing.assert_allclose(
        jacobian, (left - right)[:, c.qvel[legs.ravel()]], atol=1e-8
    )
    return geometry


def prepare(capture, output, reference_path=NEUTRAL):
    with np.load(capture / "joints.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["joint_names"], NAMES)
        np.testing.assert_allclose(
            data["command"][:, :, :5] - data["command"][-1, :, :5],
            0.0,
            atol=1e-6,
            rtol=0,
        )
        fixture = dict(
            joint_position_rad=np.median(data["state"][:, :, 0], axis=0),
            joint_velocity_rad_s=np.median(data["state"][:, :, 1], axis=0),
            pelvis_quaternion_wxyz=data["imu"][-1, :4],
        )
        captured_command = data["command"][-1]
        captured_extension = data["command_extension"][-1]
        np.testing.assert_allclose(
            data["command_extension"] - captured_extension, 0.0, atol=1e-6, rtol=0
        )
        captured_mode = data["command_mode"][-1]
    configuration = json.loads((CHECKPOINT / "configuration.json").read_text())
    layout = configuration["layout"]
    np.testing.assert_array_equal(layout["joint_names"], NAMES)
    control = json.loads(
        (
            ROOT / "checkpoint_test/configs/robot/g1_backpack_control_contract.json"
        ).read_text()
    )
    rows = control["joints"]
    np.testing.assert_array_equal([j["joint_name"] for j in rows], NAMES)
    np.testing.assert_allclose(
        [j["nominal_action_offset_rad"] for j in rows],
        layout["action_offset"],
        atol=1e-7,
    )
    np.testing.assert_allclose(
        [j["action_scale_rad"] for j in rows], layout["action_scale"], atol=1e-7
    )
    env = backpack_env_cfg(ROOT / "g1_backpack_mjlab/xmls/g1.xml")
    model = Scene(env.scene, "cpu").compile()
    c = MotionController(
        ROOT,
        dict(
            layout=layout,
            control=control,
            encoder_bias_rad=np.zeros(len(NAMES)),
            default_joint_position_rad=layout["action_offset"],
            default_joint_velocity_rad_s=np.zeros(len(NAMES)),
        ),
        model,
        None,
    )
    feet = [model.site(f"robot/{side}_foot").id for side in ("left", "right")]
    start = initialize(model, c, c.foot_geoms[0] | c.foot_geoms[1], fixture)
    yaw = Rotation.from_quat(
        fixture["pelvis_quaternion_wxyz"], scalar_first=True
    ).as_euler("xyz")[2]
    with np.load(reference_path, allow_pickle=False) as neutral:
        np.testing.assert_array_equal(neutral["joint_names"], NAMES)
        neutral_euler = Rotation.from_quat(
            neutral["root_quat_w"], scalar_first=True
        ).as_euler("xyz")
        dt = layout["policy_dt_s"]
        transfer_steps = round(TRANSFER_SECONDS / dt)
        reference = standing_reference(
            c,
            start,
            feet,
            yaw,
            neutral["joint_pos"],
            neutral_euler,
            0,
            round(TRANSITION_SECONDS / dt),
            dt,
        )
    geometry = export_geometry(c, feet, start)
    parameters = {
        key: layout[key]
        for key in (
            "action_offset",
            "action_scale",
            "history_length",
            "goal_reference_frames",
            "goal_reference_stride",
            "policy_dt_s",
            "sensor_dim",
            "actor_goal_dim",
        )
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        layout=json.dumps(parameters),
        joint_names=NAMES,
        transfer_steps=transfer_steps,
        captured_q=fixture["joint_position_rad"],
        captured_quat=fixture["pelvis_quaternion_wxyz"],
        captured_command=captured_command,
        captured_extension=captured_extension,
        captured_mode=captured_mode,
        reference_q=reference.q,
        reference_dq=reference.dq,
        reference_rotation=reference.rotation,
        reference_motion_start_step=0,
        reference_name=reference_path.name,
        soft_limits=c.soft_limits,
        joint_limits=c.joint_limits,
        torque_limits=c.torque_limits,
        kp=[j["kp_nm_per_rad"] for j in rows],
        kd=[j["kd_nm_s_per_rad"] for j in rows],
        **geometry,
    )
    print(f"机上站立包 {output}，双足正运动学和雅可比矩阵已与 MuJoCo 逐项比对")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--output", type=Path, default=HERE / "assets/standing.npz")
    parser.add_argument("--reference", type=Path, default=NEUTRAL)
    args = parser.parse_args()
    prepare(args.capture, args.output, args.reference)
