"""只读配对 G1 关节反馈和骨盆里程计，记录地面参考系中的足端估计位置。"""

import argparse
from contextlib import closing
import json
from pathlib import Path
from time import monotonic, sleep

import numpy as np

from .geometry import FootGeometry, rotation
from .observe_robot import HERE, ModeQuery, NAMES, Observer, run_folder, state_values
from .robot_standing import status_is_locked


PELVIS_TOPIC = "rt/state_estimator/odom_pelvis"
MAX_PAIR_NS = 25_000_000
CAPTURE_S = 6.0


def pelvis_reader(participant):
    from cyclonedds.builtin import BuiltinDataReader, BuiltinTopicDcpsPublication
    from cyclonedds.core import Policy, Qos
    from cyclonedds.dynamic import get_types_for_typeid
    from cyclonedds.sub import DataReader
    from cyclonedds.topic import Topic
    from cyclonedds.util import duration

    discovery = BuiltinDataReader(participant, BuiltinTopicDcpsPublication)
    deadline = monotonic() + 4
    while monotonic() < deadline:
        for pub in discovery.take(256):
            if (getattr(pub, "topic_name", None) == PELVIS_TOPIC
                    and pub.type_name == "nav_msgs::msg::dds_::Odometry_" and pub.type_id is not None):
                message_type, _ = get_types_for_typeid(participant, pub.type_id, duration(seconds=2))
                qos = Qos(Policy.Reliability.BestEffort, Policy.History.KeepLast(4))
                return DataReader(participant, Topic(participant, PELVIS_TOPIC, message_type), qos)
        sleep(0.02)
    raise RuntimeError("未发现可读取的 G1 骨盆里程计")


def xyz(vector):
    return np.array([vector.x, vector.y, vector.z])


def pair_frame(sample, reading, geometry):
    if reading is None or not hasattr(sample, "pose"):
        return None
    odom_ns = sample.sample_info.source_timestamp
    robot_ns = reading.message.sample_info.source_timestamp
    if min(odom_ns, robot_ns) <= 0 or abs(robot_ns - odom_ns) > MAX_PAIR_NS:
        return None
    pose = sample.pose.pose
    quaternion = np.array([pose.orientation.w, *xyz(pose.orientation)])
    position = xyz(pose.position)
    velocity = xyz(sample.twist.twist.linear)
    state = state_values(reading.message)
    if (not np.isfinite(np.r_[quaternion, position, velocity, state.ravel()]).all()
            or not 0.95 < np.linalg.norm(quaternion) < 1.05):
        return None
    offsets, _ = geometry.feet(state[:, 0], rotation(quaternion))
    return {
        "odom_source_ns": odom_ns,
        "lowstate_source_ns": robot_ns,
        "pelvis_position_odom_m": position,
        "pelvis_quaternion_wxyz": quaternion,
        "pelvis_velocity_child_raw": velocity,
        "joint_position_rad": state[:, 0],
        "joint_speed_rad_s": state[:, 1],
        "motor_torque_estimate_nm": state[:, 2],
        "foot_site_odom_estimate_m": position + offsets,
    }


def capture(observer, reader, geometry):
    frames = []
    frames_seen = 0
    frame_names = None
    deadline = monotonic() + CAPTURE_S
    while monotonic() < deadline:
        for sample in reader.take(4):
            if not hasattr(sample, "header"):
                continue
            frames_seen += 1
            paired = pair_frame(sample, observer.feedback()[0], geometry)
            if paired is None:
                continue
            names = (sample.header.frame_id, sample.child_frame_id)
            if frame_names is not None and names != frame_names:
                raise RuntimeError("采样期间里程计坐标系发生变化")
            frame_names = names
            frames.append(paired)
        sleep(0.002)
    if not frames:
        raise RuntimeError("没有可与关节反馈配对的骨盆里程计样本")
    columns = {key: np.array([frame[key] for frame in frames]) for key in frames[0]}
    return columns, frames_seen, frame_names


def main():
    from cyclonedds.domain import DomainParticipant

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interface", required=True)
    parser.add_argument("--bundle", type=Path, default=HERE / "assets/standing.npz")
    args = parser.parse_args()
    with np.load(args.bundle, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["joint_names"], NAMES)
        geometry = FootGeometry(data)
    with closing(Observer(args.interface)) as observer:
        query = ModeQuery()
        before = query.read()
        if not status_is_locked(before):
            raise RuntimeError("只读采样需要 G1 处于官方锁定站立")
        participant = DomainParticipant(0)
        reader = pelvis_reader(participant)
        columns, frames_seen, frame_names = capture(observer, reader, geometry)
        after = query.read()
    directory = run_folder("recovery-observation")
    np.savez_compressed(directory / "foot_odometry.npz", joint_names=NAMES, **columns)
    odom_time = columns["odom_source_ns"]
    feet = columns["foot_site_odom_estimate_m"]
    report = {
        "mode_before": before, "mode_after": after,
        "odom_samples": frames_seen, "paired_samples": len(odom_time),
        "paired_max_offset_ms": float(np.max(np.abs(odom_time - columns["lowstate_source_ns"])) / 1e6),
        "paired_odom_rate_hz": float((len(odom_time) - 1) * 1e9 / (odom_time[-1] - odom_time[0])) if odom_time[-1] > odom_time[0] else None,
        "frame": frame_names[0], "pelvis_frame": frame_names[1],
        "feet": ["left", "right"],
        "stationary_peak_foot_site_xy_change_mm": (1000 * np.linalg.norm(feet[:, :, :2] - feet[0, :, :2], axis=2).max(axis=0)).tolist(),
        "foot_load_feedback_available": False,
    }
    (directory / "observation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(directory, flush=True)
    print(json.dumps(report, ensure_ascii=False), flush=True)
    if not status_is_locked(after):
        raise RuntimeError("采样后未读到官方锁定站立")


if __name__ == "__main__":
    main()
