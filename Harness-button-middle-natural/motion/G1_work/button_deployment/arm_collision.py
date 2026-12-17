"""中位按键时检查右臂与机身的网格碰撞。"""

from itertools import combinations
from xml.etree import ElementTree

import numpy as np

from standing_handover_fixed.a483_reach import RIGHT_ARM_JOINTS
from standing_handover_fixed.observe_robot import NAMES

ARM_NAMES = [NAMES[index] for index in RIGHT_ARM_JOINTS]


def pose_map(q):
    return dict(zip(NAMES, map(float, q), strict=True))


class ArmCollision:
    def __init__(self):
        from detect_round_button import add_agent_modules
        add_agent_modules()
        from hpr_bp_g1.config import robot_model_paths
        from hpr_bp_g1.motion.kinematics import Kinematics
        from hpr_bp_g1.motion.robot import RobotDescription
        from hpr_bp_g1.motion.collision import SelfCollision

        urdf, _ = robot_model_paths("g1-bp")
        description = RobotDescription.load(urdf.with_name("robot.json"))
        kinematics = Kinematics(urdf, description, tool="right_hand")
        model = kinematics.model
        active = {model.getJointId(name) for name in ARM_NAMES}
        fixed_links = []
        for link in ElementTree.parse(urdf).getroot().findall("link"):
            if link.find("collision") is None:
                continue
            name = link.attrib["name"]
            joint = model.frames[model.getFrameId(name)].parentJoint
            while joint and joint not in active:
                joint = model.parents[joint]
            if not joint:
                fixed_links.append(name)
        self.ignored_pairs = description.allowed_contact_pairs + tuple(combinations(fixed_links, 2))
        self.meshes = SelfCollision(kinematics, urdf, ignored_pairs=self.ignored_pairs)

    def first_collision(self, frames, poses):
        for frame, joints in zip(frames, poses, strict=True):
            pairs = self.meshes.first_collision(pose_map(joints))
            if pairs is not None:
                return frame, pairs
        return None

    def check_trajectory(self, poses, start, stop):
        frames = np.arange(start, stop + 1)
        # 相邻控制帧之间再检查四个插值点。
        samples = np.linspace(start, stop, 5 * (stop - start) + 1)
        joints = np.column_stack([np.interp(samples, frames, joint) for joint in poses[start:stop + 1].T])
        hit = self.first_collision(samples, joints)
        if hit is not None:
            raise ValueError(f"第 {hit[0] + 1:.1f} 帧右臂网格重叠 {hit[1]}")
        return len(samples)
