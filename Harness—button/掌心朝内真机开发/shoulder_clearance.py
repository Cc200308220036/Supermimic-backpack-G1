"""掌心朝内按键轨迹使用的右肩间距项。"""

import mujoco
import numpy as np


SHOULDER_GEOM = "right_shoulder_yaw_collision"
BACKPACK_GEOM = "backpack_collision"
CLEARANCE_WEIGHT = 3.0


class ShoulderClearance:
    def __init__(self, model, data, dofs, *, prefix=""):
        self.model = model
        self.data = data
        self.dofs = dofs
        self.shoulder = model.geom(prefix + SHOULDER_GEOM).id
        self.body = model.geom_bodyid[self.shoulder]
        self.clearances = (
            (model.geom(prefix + BACKPACK_GEOM).id, .014),
            (model.geom(prefix + "torso_collision").id, .008),
        )
        self.segment = np.empty((2, 3))
        self.jacobian = np.empty((3, model.nv))
        # 固定腕滚转后，第三个求解变量是肩偏航角。
        self.pose_weight = np.diag([.004, .004, .030, .004, .004, .004])

    def terms(self, *, derivative=False):
        for geom, margin in self.clearances:
            distance = mujoco.mj_geomDistance(self.model, self.data, geom, self.shoulder, margin, self.segment)
            if not derivative:
                yield CLEARANCE_WEIGHT * max(0., margin - distance)
            elif distance >= margin or abs(distance) < 1e-10:
                yield np.zeros(len(self.dofs))
            else:
                fixed_point, shoulder_point = self.segment
                normal = (shoulder_point - fixed_point) / distance
                # 背包与躯干相连，右臂关节只改变肩部最近点的位置。
                mujoco.mj_jac(self.model, self.data, self.jacobian, None, shoulder_point, self.body)
                yield -CLEARANCE_WEIGHT * (normal @ self.jacobian[:, self.dofs])
