"""在原全身参考姿态上离线重算右臂七轴。"""
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from simulate import ARM, HERE, TIP_OFFSET, a483
from button_deployment.__main__ import BUNDLE, LIMITS, load_calibrated_clip
from button_deployment.press_kinematics import RecordedArm, make_waypoints


class ReferenceArm(RecordedArm):
    """复用离线求解器，采用与全身仿真一致的中指指尖。"""

    def __init__(self, joints, base_matrices, kinematics_path):
        self.model = mujoco.MjModel.from_xml_path(str(kinematics_path))
        self.data = mujoco.MjData(self.model)
        indices = np.array([self.model.joint(name).qposadr.item() for name in a483.NAMES])
        self.arm_qpos = indices[ARM]
        self.dofs = [self.model.joint(a483.NAMES[i]).dofadr.item() for i in ARM]
        self.hand = self.model.site("right_middle_fingertip").id
        self.body = self.model.site_bodyid[self.hand]
        np.testing.assert_allclose(self.model.site_pos[self.hand], TIP_OFFSET)
        self.jacobian = np.empty((3, self.model.nv))
        feet = [self.model.site(f"{side}_foot").id for side in ("left", "right")]
        soles = [i for i in range(self.model.ngeom) if "_foot" in self.model.geom(i).name]
        radius, length = self.model.geom_size[soles, :2].T
        self.poses = np.tile(self.model.qpos0, (len(joints), 1))
        self.poses[:, indices] = joints
        self.poses[:, 3:7] = Rotation.from_matrix(base_matrices).as_quat(scalar_first=True)
        for pose in self.poses:
            pose[:3] = 0.
            self.data.qpos[:] = pose
            mujoco.mj_kinematics(self.model, self.data)
            pose[:2] = -self.data.site_xpos[feet, :2].mean(axis=0)
            pose[2] = -(self.data.geom_xpos[soles, 2] - radius
                        - np.abs(self.data.geom_xmat[soles, 8]) * length).min()

    def hand_at(self, arm):
        self.data.qpos[self.arm_qpos] = arm
        mujoco.mj_kinematics(self.model, self.data)
        return self.data.site_xpos[self.hand]


def main():
    package = a483.A483Package(BUNDLE, LIMITS)
    entry, clip, _ = load_calibrated_clip(package, "mid_button_push_002__A484")
    with np.load(HERE / "真机右臂参考.npz", allow_pickle=False) as data:
        saved = {k: v for k, v in data.items()}
    target = saved["target_xyz"]
    source = clip.original_joints[:, :len(a483.NAMES)]
    orientation = clip.heading_for(np.eye(3)) @ clip.orientations
    recorded = ReferenceArm(source, orientation, HERE / "fingertip_kinematics.xml")
    goals, weights, span = make_waypoints(target, recorded.positions(source[:, ARM]), entry)
    limits = np.broadcast_to(package.soft_limits[ARM], (len(source),len(ARM),2))
    start, lifted, _, first, last, _, finish = span
    original = source[:, ARM].copy()
    preferred = saved["joint_position_rad"][:, ARM].copy()
    solved = recorded.solve(preferred, original, goals, weights, limits, package.motor.step_limit,
                            span, lift_step=.04)
    errors = recorded.positions(solved) - goals
    stat = np.linalg.norm(errors[first:last + 1, 1:], axis=1)
    if np.max(stat) > .002:
        raise RuntimeError(f"右臂按压参考的键面偏差达 {1000*np.max(stat):.2f} 毫米")
    new_q = source.copy()
    new_q[:, ARM] = solved
    other = np.setdiff1d(np.arange(len(a483.NAMES)), ARM)
    np.testing.assert_array_equal(new_q[:, other], source[:, other])
    np.testing.assert_array_equal(solved[[start,finish]], original[[start,finish]])
    saved["joint_position_rad"] = new_q
    saved["reference_tip_xyz"] = recorded.positions(solved)
    saved["planned_tip_xyz"] = goals
    np.savez_compressed(HERE / "右臂参考.npz", **saved)
    print(f"仅重算右臂七轴。{first + 1}–{last + 1} 帧的参考键面偏差中位数 {1000*np.median(stat):.3f} 毫米")


if __name__ == "__main__":
    main()
