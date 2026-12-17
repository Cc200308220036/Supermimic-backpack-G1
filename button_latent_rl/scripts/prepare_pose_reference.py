"""从原工程的三条标定轨迹提取伸手与收手两段的关节姿势。"""

import argparse
from pathlib import Path

import numpy as np
import mujoco
from button_deployment import __main__ as original
from standing_handover_fixed import a483
from env.latent_decoder_action import joint_rows, standing_pose
from env.wall_button_scene import distal_sign, hand_path_point
from standing_handover_fixed.geometry import rotation


def prepare(output, timed_arms=False):
    package = a483.A483Package(original.BUNDLE, original.LIMITS)
    names = [row["joint_name"] for row in joint_rows()]
    np.testing.assert_array_equal(names, a483.NAMES)
    q, quat = standing_pose()
    measurement = (q, rotation(quat))
    height = original.pelvis_positions([measurement])[0, 2]
    clips, targets, sources = [], [], []
    frames, events, hands = [], [], []
    for stem in (
        "low_button_under_push_001__A484",
        "mid_button_push_002__A484",
        "high_button_push_001__A480",
    ):
        entry = next(e for e in original.CALIBRATIONS if e.path.stem == stem)
        if timed_arms and entry.target[2] < 0:
            continue
        _, clip, info = original.prepare(
            package, entry.target, height, stem, measurement_pose=measurement
        )
        peak = info["press_frame"] - 1
        joints = clip.joints[:, : len(names)]
        if timed_arms:
            # 原工程在按压平台前用 22 帧从墙前预按点推进。
            hold = entry.clearance_hold or entry.hold_frames
            frames.append(joints.copy())
            events.append([peak - hold - 22, peak, peak + hold, len(joints) - 1])
            model = mujoco.MjModel.from_xml_path(str(original.KINEMATICS))
            data = mujoco.MjData(model)
            pos = [model.joint(name).qposadr.item() for name in names]
            hand = model.geom("right_hand_collision").id
            distal = distal_sign(model, hand)
            heading = clip.heading_for(np.eye(3))
            hand_path = []
            for angles, root, rot in zip(
                joints, clip.root_positions, clip.orientations, strict=True
            ):
                data.qpos[:3] = heading @ (root - clip.root_positions[0])
                mujoco.mju_mat2Quat(data.qpos[3:7], (heading @ rot).ravel())
                data.qpos[pos] = angles
                mujoco.mj_kinematics(model, data)
                axis = data.geom_xmat[hand].reshape(3, 3)[:, 2]
                hand_path.append(
                    hand_path_point(
                        data.geom_xpos[hand],
                        axis,
                        np.array([1.0, 0.0, 0.0]),
                        *model.geom_size[hand, :2],
                        distal,
                    )
                )
            hands.append(np.asarray(hand_path))
            targets.append(entry.target)
            sources.append(stem)
            continue
        # 两段都以身侧为起点、按压为终点，收手时进度自然递减。
        segments = []
        for start in (0, len(joints) - 1):
            indices = np.linspace(start, peak, 101)
            segments.append(
                np.stack(
                    [
                        np.interp(indices, np.arange(len(joints)), col)
                        for col in joints.T
                    ],
                    axis=1,
                )
            )
        clips.append(segments)
        targets.append(entry.target)
        sources.append(stem)
    if timed_arms:
        size = max(map(len, frames))
        padded = np.asarray(
            [np.pad(f, ((0, size - len(f)), (0, 0)), mode="edge") for f in frames],
            np.float32,
        )
        padded_hands = [
            np.pad(f, ((0, size - len(f)), (0, 0)), mode="edge") for f in hands
        ]
        np.savez_compressed(
            output,
            arms=padded[:, :, 15:],
            lower_body=padded[:, :, :15],
            lower_names=names[:15],
            hands=np.asarray(padded_hands, np.float32),
            events=events,
            targets=targets,
            names=names[15:],
            sources=sources,
            dt=package.dt,
        )
        return
    np.savez(
        output,
        joints=np.asarray(clips, np.float32),
        targets=targets,
        names=names,
        sources=sources,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--timed-arms", action="store_true", help="导出中高位全身逐拍轨迹、手位和阶段时间"
    )
    args = parser.parse_args()
    prepare(args.output, args.timed_arms)
