"""从最近一次掌心朝内仿真提取机上使用的参考与离线回放输入。"""

import importlib.util
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation


HERE = Path(__file__).resolve().parent
SIMULATION = HERE.parent / "中位按键全身仿真"
REPLAY = SIMULATION / "掌心朝内复跑-ISF1ka" / "trajectory.npz"


def main():
    spec = importlib.util.spec_from_file_location("palm_simulation", SIMULATION / "simulate.py")
    simulation = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(simulation)
    with np.load(simulation.SOURCE, allow_pickle=False) as original:
        names = original["joint_names"]
        joints = original["joint_position_rad"]
        yaw = float(original["anchor_yaw_deg"])
        rotation = Rotation.from_euler("z", -yaw, degrees=True).as_matrix() @ original["pelvis_rotation"]
        marker = original["target_xyz"]
    package = simulation.a483.A483Package(simulation.STANDING, simulation.LIMITS)
    with patch.object(simulation.scene, "BUNDLE", simulation.STANDING):
        _, controller, feet, _, _ = simulation.scene.build_scene(lambda spec: simulation.add_fixture(spec, marker))
    q, attitude, goals, hand_attitude, _, _, times, waypoints = simulation.make_plan(
        controller, feet, package, joints, rotation, marker,
    )
    with np.load(REPLAY, allow_pickle=False) as replay:
        np.testing.assert_array_equal(q, replay["candidate_planned_joints"])
        np.testing.assert_array_equal(goals, replay["candidate_waypoint_path"])
        frames = np.flatnonzero(replay["candidate_frame"] == 0)[0] + np.arange(len(q))
        np.testing.assert_array_equal(replay["candidate_frame"][frames], np.arange(len(q)))
        before = replay["candidate_qpos"][frames - 1]
        state_q = before[:, controller.qpos]
        state_qd = replay["candidate_joint_speed"][frames]
        state_rotation = Rotation.from_quat(before[:, 3:7], scalar_first=True).as_matrix()
        state_gyro = replay["candidate_gyro"][frames]
        gains = replay["candidate_command"][frames, :, 1:]
    np.savez_compressed(
        HERE / "palm_inward.npz", joint_names=names, period_s=package.dt,
        q=q, attitude=attitude, goals=goals, hand_attitude=hand_attitude, marker=marker,
        waypoint_times_s=times, waypoints_m=waypoints,
        state_q=state_q, state_qd=state_qd, state_rotation=state_rotation, state_gyro=state_gyro,
        gains=gains,
    )
    print(f"已导出 {len(q)} 帧参考与 {len(times)} 个路径点")


if __name__ == "__main__":
    main()
