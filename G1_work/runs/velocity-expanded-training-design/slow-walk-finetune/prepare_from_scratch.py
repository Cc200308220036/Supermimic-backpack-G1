"""准备从零训练动作包、按原片留出的清单和独立评测路线。"""

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import torch
from onnx.reference import ReferenceEvaluator

from evaluate import DT, FPS, Geometry, StraightLineFeedback, cfg, gait, schedule
from prepare_slow_walk import forward_axis, pack_dataset, reference, write_candidate
from train import DESIGN, prepare, read, recording_group, write


class MirroredVelocity:
    """在实际物理回放中镜像速度控制器的观测与关节目标。"""

    def __init__(self, network, controller):
        self.network = network
        names = controller.layout["joint_names"]
        swapped = [
            "right_" + n[5:]
            if n.startswith("left_")
            else "left_" + n[6:]
            if n.startswith("right_")
            else n
            for n in names
        ]
        self.order = np.array([names.index(name) for name in swapped])
        self.sign = np.array(
            [-1 if n.endswith(("_yaw_joint", "_roll_joint")) else 1 for n in names]
        )
        self.observation_ends = (
            np.cumsum([3, 3, len(names), len(names), len(names)])
            * controller.layout["history_length"]
        )
        self.offset, self.scale = controller.offset, controller.scale
        self.position_origin = controller.default_pos - controller.bias
        self.velocity_origin = controller.default_vel

    def action(self, value):
        return (
            self.joints(self.offset + self.scale * value) - self.offset
        ) / self.scale

    def joints(self, value):
        return value[..., self.order] * self.sign

    def run(self, outputs, inputs):
        obs = inputs["obs"].copy()
        gravity, gyro, position, speed, previous, command = np.split(
            obs[0], self.observation_ends
        )
        gravity.reshape(-1, 3)[:, 1] *= -1
        gyro.reshape(-1, 3)[:, [0, 2]] *= -1
        for values, origin in (
            (position, self.position_origin),
            (speed, self.velocity_origin),
        ):
            array = values.reshape(-1, len(self.order))
            array[:] = self.joints(array + origin) - origin
        previous[:] = self.action(previous.reshape(-1, len(self.order))).ravel()
        command[1:] *= -1
        result = self.network.run(outputs, {"obs": obs})
        return [self.action(result[0]).astype(result[0].dtype)]


def record_start(model, controller, feet, network, geo, speed, ramp, shift):
    goals, phases = schedule(
        [
            (1.0, 0.0, "站立"),
            (ramp, speed, "起步加速"),
            (4, speed, "持续前行"),
            (2, 0, "停车制动"),
            (3, 0, "原地停稳"),
        ]
    )
    # 起步前小幅移重心，采集不同先迈脚的实际轨迹。
    goals[32:50, 1] = np.sin(np.linspace(0, np.pi, 18)) * shift
    with np.load(cfg["inputs"]["standing_pose"], allow_pickle=False) as stance:
        start = gait.load_start(model, controller, stance, 0, False)
    data = gait.run(
        model,
        controller,
        feet,
        start,
        network,
        goals,
        command_filter=StraightLineFeedback(start, 0.10),
        record_substeps=True,
    )
    if data["fell"]:
        return None

    order = np.r_[np.arange(7), controller.qpos]
    poses, substeps = data["qpos"][:, order], data["substep_qpos"][:, order]
    np.testing.assert_array_equal(substeps[::4], poses)
    support = data["force"] > 10
    velocity = data["velocity"]
    planar = np.linalg.norm(velocity[:, :2], axis=1)
    settled = (
        (planar[-FPS:] < 0.05)
        & (abs(velocity[-FPS:, 2]) < 0.10)
        & support[-FPS:].all(1)
    )
    lo, hi = np.flatnonzero(phases == "持续前行")[[0, -1]]
    lo += FPS
    axis = forward_axis(poses[0, 3:7])
    actual = float((poses[hi + 1, :2] - poses[lo, :2]) @ axis / ((hi + 1 - lo) * DT))
    if not settled.all() or abs(actual - speed) > max(0.020, 0.05 * speed):
        return None
    foot_positions, *_ = geo.inspect(poses)
    lands = np.argwhere(~support[:-2] & support[1:-1] & support[2:])
    strikes = [
        (k, i)
        for k, i in lands
        if k >= FPS - 1
        and (foot_positions[k + 2, i, :2] - foot_positions[FPS, i, :2]) @ axis > 0.018
    ]
    if {i for _, i in strikes} != {0, 1}:
        return None
    *_, gaps = geo.inspect(substeps, True, check_upper_body=True)
    if gaps.min() <= 0:
        return None
    foot = ("left", "right")[strikes[0][1]]
    stats = dict(
        actual_hold_m_s=actual,
        first_forward_landing=foot,
        preparation_lateral_m_s=shift,
        ramp_s=ramp,
        min_hand_gap_mm=(1000 * gaps.min(0)).tolist(),
        completed=True,
    )
    phases_to_keep = (
        {"起步加速", "持续前行", "停车制动", "原地停稳"}
        if speed in (0.10, 0.50)
        else {"起步加速", "持续前行"}
    )
    intervals = []
    for name in dict.fromkeys(phases):
        if name in phases_to_keep:
            selected = np.flatnonzero(phases == name)
            intervals.append(
                dict(phase=name, frames=[int(selected[0]), int(selected[-1] + 1)])
            )
    row = dict(
        clip_id=f"g1_start_{round(speed * 100):02d}_{foot}",
        target_m_s=speed,
        frames=len(poses),
        duration_s=(len(poses) - 1) * DT,
        variant="physical_start_stop",
        cruise_frames=[int(lo), int(hi)],
        teacher_phases=intervals,
        metrics=stats,
    )
    ref = reference(poses, controller.layout["joint_names"])
    tracking = dict(
        poses=substeps,
        force=data["force"],
        slip=data["slip"],
        velocity=np.column_stack((velocity[:, 0], planar, velocity[:, 2])),
        completed=True,
    )
    return row, ref, tracking, np.arange(len(poses)) * DT


def extend_supplement(source, teacher, target):
    manifest = read(source / "selection.json")
    report = read(source / "metrics.json")
    model, controller, feet = gait.scene()
    network = ReferenceEvaluator(onnx.load(str(teacher / "policy_velocity.onnx")))
    mirrored = MirroredVelocity(network, controller)
    geo = Geometry(controller.layout["joint_names"])
    with TemporaryDirectory(dir=target.parent) as temp:
        stage = Path(temp)
        for name in ("references", "tracking"):
            (stage / name).mkdir()
        for clip in manifest["clips"]:
            key = clip["clip_id"]
            shutil.copyfile(source / clip["path"], stage / "references" / f"{key}.npz")
            shutil.copyfile(
                source / "tracking" / f"{key}.npz", stage / "tracking" / f"{key}.npz"
            )
        for speed in (0.10, 0.15, 0.30, 0.50):
            seen = set()
            for actor, ramp, shift in (
                (network, 2.0, 0.0),
                (mirrored, 2.0, 0.0),
                (network, 1.2, 0.05),
                (mirrored, 1.2, -0.05),
                (network, 1.6, -0.03),
                (mirrored, 1.6, 0.03),
                (network, 2.4, 0.0),
                (mirrored, 2.4, 0.0),
            ):
                outcome = record_start(
                    model, controller, feet, actor, geo, speed, ramp, shift
                )
                if outcome is None:
                    continue
                row, ref, tracking, time = outcome
                foot = row["metrics"]["first_forward_landing"]
                if foot in seen:
                    continue
                seen.add(foot)
                row["metrics"]["mirrored_controller"] = actor is mirrored
                write_candidate(stage, row, ref, tracking, time)
                report["runs"].append(row)
                print(row["clip_id"], row["metrics"], flush=True)
                if len(seen) == 2:
                    break
            print(f"起步覆盖 {speed:.2f} {sorted(seen)}", flush=True)
            if seen != {"left", "right"}:
                raise ValueError(f"起步参考需补齐两侧先迈样本 {speed:.2f}")
        report["from_scratch_supplement"] = dict(
            source=str(source), teacher_checkpoint=str(teacher)
        )
        packed = stage / "dataset"
        pack_dataset(stage, packed, report, report["runs"])
        packed.rename(target)


def pack_held_out(base, cut, output):
    names = read(base / "motion_names.json")
    ends = np.load(base / "motion_ends.npy")
    starts = np.r_[0, ends[:-1]]
    requested = set(cut)
    rows = [i for i, name in enumerate(names) if name in requested]
    lengths = (ends - starts)[rows]
    packed = output / "packed"
    packed.mkdir(parents=True)
    for name in ("joint_names.json", "fps.npy"):
        shutil.copyfile(base / name, packed / name)
    for file in sorted(base.glob("*.npy")):
        if file.name in {"motion_ends.npy", "fps.npy"}:
            continue
        array = np.load(file, mmap_mode="r")
        np.save(
            packed / file.name,
            np.concatenate([array[starts[i] : ends[i]] for i in rows]),
        )
    write(packed / "motion_names.json", [names[i] for i in rows])
    np.save(packed / "motion_ends.npy", lengths.cumsum())
    with (output / "velocity-reference.jsonl").open("w") as stream:
        for i, length in enumerate(lengths):
            stream.write(json.dumps(dict(index=i, start=0, end=int(length))) + "\n")
    return int(lengths.sum())


def prepare_run(source, teacher, run):
    if run.exists():
        raise FileExistsError(run)
    run.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=run.parent) as temp:
        staged = Path(temp) / "run"
        staged.mkdir()
        supplement = staged / "supplement"
        extend_supplement(source, teacher, supplement)
        design = read(DESIGN)
        design["initialize_from"] = None
        design.pop("parent_total_iterations", None)
        design["status"] = "第一阶段随机初始化，第二阶段由第一阶段检查点接续。"
        inputs = design["inputs"]
        inputs["remove_held_out_sources"] = True
        phase = design["phases"][1]
        phase.update(
            transition_low_hold_steps=250,
            parking_gears=[0.10, 0.50],
            small_correction_commands=True,
            low_speed_precision=dict(weight=0.10, error_scale_m_s=0.035),
        )
        excluded = set(read(Path(inputs["existing_exclusions"]))["excluded_sources"])
        excluded.update(inputs["added_excluded_sources"])
        base = Path(inputs["motion_file"])
        names = read(base / "motion_names.json")
        cut = [name for name in names if recording_group(name) in excluded]
        holdout_frames = pack_held_out(base, cut, staged / "holdout-motion")
        manifest = [
            json.loads(line)
            for line in Path(inputs["external_motion_manifest"])
            .read_text()
            .splitlines()
        ]
        held_out = [
            row for row in manifest if recording_group(row["clip_id"]) in excluded
        ]
        write(
            staged / "held-out-sources.json",
            dict(
                excluded_sources=sorted(excluded),
                packed_excerpts=cut,
                source_manifest=held_out,
                original_holdout=inputs["existing_exclusions"],
            ),
        )
        velocity = staged / "velocity"
        velocity.mkdir()
        dataset = prepare(design, supplement, velocity)
        training_names = read(dataset / "packed/motion_names.json")
        assert not any(recording_group(name) in excluded for name in training_names)
        write(staged / "training-design.json", design)
        selection = read(dataset / "selection.json")
        selection["supplement"] = str(run / "supplement")
        write(dataset / "selection.json", selection)
        path = dataset / "external-motion-manifest.jsonl"
        path.write_text(
            path.read_text().replace(str(supplement), str(run / "supplement"))
        )
        supp = read(supplement / "selection.json")
        write(
            staged / "dataset-summary.json",
            dict(
                training_clips=len(training_names),
                training_frames=int(np.load(dataset / "packed/motion_ends.npy")[-1]),
                physically_excluded_clips=len(cut),
                held_out_motion_frames=holdout_frames,
                excluded_source_count=len(excluded),
                supplemental_clips=supp["packed_clips"],
                supplemental_frames=supp["packed_frames"],
                by_phase=dict(Counter(row["phase"] for row in selection["clips"])),
            ),
        )
        write(
            staged / "held-out-routes.json",
            {
                "mixed-047": [
                    (1, 0, "站立"),
                    (1.6, 0.42, "起步"),
                    (2.1, 0.42, "高速保持"),
                    (4.7, 0.10, "连续降速"),
                    (5.2, 0.10, "降速后低速保持"),
                    (2.7, 0.27, "连续升速"),
                    (2.5, 0.27, "高速保持"),
                    (1.8, 0, "减速停车"),
                    (3, 0, "停稳"),
                ],
                "long-030": [
                    (1, 0, "站立"),
                    (2, 0.30, "起步"),
                    (36, 0.30, "高速保持"),
                    (2.4, 0, "减速停车"),
                    (3, 0, "停稳"),
                ],
            },
        )
        staged.rename(run)
    print((run / "dataset-summary.json").read_text(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("teacher", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    prepare_run(
        args.source.resolve(strict=True),
        args.teacher.resolve(strict=True),
        args.output.resolve(),
    )
