"""G1 双腿运动学，用于机内估算两脚相对位置。"""

import numpy as np


def rotation(quaternion):
    w, x, y, z = np.asarray(quaternion) / np.linalg.norm(quaternion)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


class FootGeometry:
    def __init__(self, data):
        self.index = data["leg_index"]
        self.body_position = data["leg_body_position"]
        self.body_rotation = data["leg_body_rotation"]
        self.axis = data["leg_axis"]
        self.q0 = data["leg_q0"]
        self.foot = data["foot_site_position"]

    def separation(self, q, base):
        left, _ = self._foot_pose(0, q[self.index[0]], base)
        right, _ = self._foot_pose(1, q[self.index[1]], base)
        return left - right

    def foot_poses(self, q, base):
        return tuple(self._foot_pose(side, q[index], base) for side, index in enumerate(self.index))

    def _foot_pose(self, side, angles, base, jacobian=None):
        point, rot = np.zeros(3), base
        if jacobian is not None:
            origins = np.empty((len(angles), 3))
            axes = np.empty_like(origins)
        for j, angle in enumerate(angles):
            point = point + rot @ self.body_position[side, j]
            rot = rot @ self.body_rotation[side, j]
            axis = self.axis[side, j]
            if jacobian is not None:
                origins[j] = point
                axes[j] = rot @ axis
            half = (angle - self.q0[side, j]) / 2
            rot = rot @ rotation(np.r_[np.cos(half), np.sin(half) * axis])
        tip = point + rot @ self.foot[side]
        if jacobian is not None:
            jacobian[:3] = np.cross(axes, tip - origins).T
            jacobian[3:] = axes.T
        return tip, rot

    def shifted_pelvis(self, q, base, shift, limits):
        """为骨盆平移求解关节参考，保持两只脚的世界位置和朝向。"""
        result = q.copy()
        for side, indexes in enumerate(self.index):
            position, orientation = self._foot_pose(side, q[indexes], base)
            target = position - shift
            jacobian = np.empty((6, len(indexes)))
            lower, upper = limits[indexes].T
            angles = np.clip(q[indexes], lower, upper)
            for _ in range(12):
                point, rot = self._foot_pose(side, angles, base, jacobian)
                skew = (orientation @ rot.T - rot @ orientation.T) / 2
                turn = np.array([skew[2, 1], skew[0, 2], skew[1, 0]])
                distance = target - point
                if np.linalg.norm(distance) < 1e-5 and np.linalg.norm(turn) < 1e-4:
                    break
                delta = np.linalg.lstsq(jacobian, np.r_[distance, turn], rcond=1e-5)[0]
                angles = np.clip(angles + np.clip(delta, -.12, .12), lower, upper)
            else:
                raise RuntimeError("当前站姿无法在关节软限位内构造双脚原位的后移参考")
            result[indexes] = angles
        return result
