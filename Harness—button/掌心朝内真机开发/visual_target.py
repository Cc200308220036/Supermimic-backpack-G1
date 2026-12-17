"""掌心朝内轨迹使用的键位修正。"""

import numpy as np

from standing_handover_fixed.control import smoothstep


MAX_VISUAL_CORRECTION_M = 0.10


def visual_offset(marker, reference_marker):
    marker = np.asarray(marker, dtype=float)
    if marker.shape != (3,) or not np.isfinite(marker).all() or marker[0] <= 0:
        raise ValueError("键帽位置须为机器人前方的有效三维坐标")
    offset = marker - reference_marker
    distance = float(np.linalg.norm(offset))
    if distance > MAX_VISUAL_CORRECTION_M + 1e-9:
        raise ValueError(f"键帽距参考点 {distance * 1000:.1f} 毫米，视觉修正范围为 100 毫米")
    return offset


def correction_weights(frame_time, waypoint_times):
    out = smoothstep(
        (waypoint_times[-1] - frame_time) / (waypoint_times[-1] - waypoint_times[9]),
    )
    position = smoothstep(frame_time / waypoint_times[4]) * out
    # 近身键位在抬高后再收近，内侧偏移在前推前逐渐补齐。
    late_start = waypoint_times[3]
    near = smoothstep((frame_time - late_start) / (waypoint_times[5] - late_start)) * out
    inward = smoothstep((frame_time - late_start) / (waypoint_times[6] - late_start)) * out
    approach, press, leave, withdraw = waypoint_times[5:9]
    pressure = smoothstep((frame_time - approach) / (press - approach)) * smoothstep(
        (withdraw - frame_time) / (withdraw - leave),
    )
    return np.stack((position, near, inward, pressure), axis=-1)


def corrected_tip(goal, weights, offset):
    position, near, inward, pressure = np.moveaxis(weights, -1, 0)
    x_weight = near if offset[0] < 0 else position
    y_weight = inward if offset[1] > 0 else position
    result = goal + np.stack((x_weight, y_weight, position), axis=-1) * offset
    forward = max(0., float(offset[0]))
    lower = max(0., -float(offset[2]))
    # 低位远键的手端压入量受伸臂姿态和位置增益影响，在触键段补足。
    result[..., 0] += pressure * (.08 * forward + .12 * min(forward, lower))
    return result


def corrected_hand_attitude(attitude, weights, offset):
    angle = 2 * max(0., -float(offset[2])) * weights[..., 0]
    sin = np.sin(angle)[..., None]
    cos = np.cos(angle)[..., None]
    result = attitude.copy()
    result[..., 0, :] = cos * attitude[..., 0, :] + sin * attitude[..., 2, :]
    result[..., 2, :] = -sin * attitude[..., 0, :] + cos * attitude[..., 2, :]
    return result
