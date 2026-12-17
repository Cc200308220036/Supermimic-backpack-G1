"""G1 双腿运动学，用于机内估算两脚相对位置。"""

import numpy as np

from .control import relative_foot_correction


def rotation(quaternion):
    w, x, y, z = np.asarray(quaternion) / np.linalg.norm(quaternion)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def yaw_align(source, target):
    yaw = np.arctan2(target[1, 0], target[0, 0]) - np.arctan2(
        source[1, 0], source[0, 0]
    )
    return rotation([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])


def fade_rotation_alignment(reference, start, progress):
    alignment = start @ reference[0].T
    skew = (alignment - alignment.T) * 0.5
    sine = np.linalg.norm([skew[2, 1], skew[0, 2], skew[1, 0]])
    if sine < 1e-9:
        return reference
    cosine = (np.trace(alignment) - 1) * 0.5
    axis = skew / sine
    angle = (1 - progress[:, None, None]) * np.arctan2(sine, cosine)
    adjustment = np.eye(3) + np.sin(angle) * axis + (1 - np.cos(angle)) * (axis @ axis)
    return adjustment @ reference


class FootGeometry:
    def __init__(self, data):
        self.index = data["leg_index"]
        self.body_position = data["leg_body_position"]
        self.body_rotation = data["leg_body_rotation"]
        self.axis = data["leg_axis"]
        self.q0 = data["leg_q0"]
        self.foot = data["foot_site_position"]
        self.axis_cross = np.cross(self.axis[..., None, :], np.eye(3)).swapaxes(-1, -2)
        axis_squared = np.sum(self.axis * self.axis, axis=-1)
        self.axis_squared = axis_squared
        self.axis_square = (
            self.axis[..., :, None] * self.axis[..., None, :]
            - axis_squared[..., None, None] * np.eye(3)
        )

    def feet(self, q, base):
        half = (np.asarray(q)[self.index] - self.q0) / 2
        sine, cosine = np.sin(half), np.cos(half)
        twice_over_norm_squared = 2 / (cosine**2 + self.axis_squared * sine**2)
        sine_factor = (twice_over_norm_squared * sine * cosine)[..., None, None]
        square_factor = (twice_over_norm_squared * sine**2)[..., None, None]
        joint_rotation = np.eye(3) + sine_factor * self.axis_cross + square_factor * self.axis_square

        point = np.zeros((len(self.index), 3))
        rot = base
        origins = np.empty((*self.index.shape, 3))
        axes = np.empty_like(origins)
        for joint in range(self.index.shape[1]):
            point = point + (rot @ self.body_position[:, joint, :, None])[..., 0]
            rot = rot @ self.body_rotation[:, joint]
            origins[:, joint] = point
            axes[:, joint] = (rot @ self.axis[:, joint, :, None])[..., 0]
            rot = rot @ joint_rotation[:, joint]
        tips = point + (rot @ self.foot[..., None])[..., 0]
        jacobians = np.cross(axes, tips[:, None] - origins).swapaxes(-1, -2)
        return tips, jacobians

    def separation(self, q, base):
        tips, jacobians = self.feet(q, base)
        return tips[0] - tips[1], np.concatenate((jacobians[0], -jacobians[1]), axis=1)

    def correction(self, anchor, q, base, *, foot_kinematics=None):
        if foot_kinematics is None:
            foot_kinematics = self.separation(q, base)
        separation, jacobian = foot_kinematics
        correction = np.zeros(len(q))
        correction[self.index.ravel()] = relative_foot_correction(
            anchor - separation, jacobian
        )
        return correction
