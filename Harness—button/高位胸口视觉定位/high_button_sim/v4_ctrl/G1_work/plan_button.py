"""Minimal shim for world_from_level used by v4_ctrl press_kinematics."""
import numpy as np


def world_from_level(base):
    forward = np.asarray(base[:2, 0], dtype=float).copy()
    length = float(np.linalg.norm(forward))
    if length < 1e-6:
        raise ValueError("骨盆前向的水平投影过小")
    x, y = forward / length
    return np.array([[x, -y, 0.0], [y, x, 0.0], [0.0, 0.0, 1.0]], dtype=float)
