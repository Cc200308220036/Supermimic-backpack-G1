"""将新慢走参考加入原训练库，沿用项目速度编码器补训入口。"""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

import numpy as np

RUN = Path(__file__).resolve().parent
WORK = RUN.parents[2]
SUPPLEMENT = WORK / "data/slow-forward-walk-015-050"
DESIGN = RUN.parent / "training-design.json"


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def recording_group(name):
    return re.sub(r"_M(?=\.csv$)", "", name.rsplit("@", 1)[0])


def prepare(config, supplement, output):
    inputs = config["inputs"]
    base = Path(inputs["motion_file"])
    added = supplement / "packed"
    dataset = output / "motions"
    if (dataset / "selection.json").is_file():
        previous = read(dataset / "selection.json").get("supplement")
        if previous is None and supplement == SUPPLEMENT and output == RUN:
            return dataset
        if previous != str(supplement):
            raise ValueError(f"已有动作包使用其他补充数据 {dataset}")
        return dataset
    with TemporaryDirectory(dir=output) as temp:
        stage = Path(temp) / "motions"
        packed = stage / "packed"
        packed.mkdir(parents=True)
        for name in ("joint_names.json", "fps.npy"):
            if (base / name).read_bytes() != (added / name).read_bytes():
                a, b = (
                    (
                        read(p / name)
                        if name.endswith(".json")
                        else np.load(p / name).item()
                    )
                    for p in (base, added)
                )
                if a != b:
                    raise ValueError(f"动作包格式不同 {name}")
            shutil.copyfile(base / name, packed / name)
        names, new_names = (read(p / "motion_names.json") for p in (base, added))
        ends, new_ends = (np.load(p / "motion_ends.npy") for p in (base, added))
        excluded = set()
        if inputs.get("remove_held_out_sources"):
            excluded = set(
                read(Path(inputs["existing_exclusions"]))["excluded_sources"]
            )
            excluded.update(inputs["added_excluded_sources"])
        kept = np.flatnonzero([recording_group(name) not in excluded for name in names])
        if not len(kept):
            raise ValueError("留出后没有训练动作")
        old_to_new = {int(index): new for new, index in enumerate(kept)}
        starts = np.r_[0, ends[:-1]]
        retained_ends = np.cumsum((ends - starts)[kept])
        n, m = int(retained_ends[-1]), int(new_ends[-1])
        runs = np.split(kept, np.flatnonzero(np.diff(kept) != 1) + 1)
        ranges = [(int(starts[run[0]]), int(ends[run[-1]])) for run in runs]
        for field in sorted(base.glob("*.npy")):
            if field.name in ("motion_ends.npy", "fps.npy"):
                continue
            old = np.load(field, mmap_mode="r")
            new = np.load(added / field.name, mmap_mode="r")
            if old.dtype != new.dtype or old.shape[1:] != new.shape[1:]:
                raise ValueError(f"动作数组格式不同 {field.name}")
            combined = np.lib.format.open_memmap(
                packed / field.name,
                mode="w+",
                dtype=old.dtype,
                shape=(n + m, *old.shape[1:]),
            )
            cursor = 0
            for lo, hi in ranges:
                combined[cursor : cursor + hi - lo] = old[lo:hi]
                cursor += hi - lo
            combined[n:] = new
            combined.flush()
            np.testing.assert_array_equal(combined[n:], new)
        write(packed / "motion_names.json", [names[i] for i in kept] + new_names)
        np.save(packed / "motion_ends.npy", np.r_[retained_ends, n + new_ends])

        reference = stage / "velocity-reference.jsonl"
        manifest = stage / "external-motion-manifest.jsonl"
        if excluded:
            with (
                Path(inputs["velocity_reference_index"]).open() as src,
                reference.open("w") as dst,
            ):
                for line in src:
                    row = json.loads(line)
                    if row["index"] in old_to_new:
                        dst.write(
                            json.dumps(row | {"index": old_to_new[row["index"]]}) + "\n"
                        )
            with (
                Path(inputs["external_motion_manifest"]).open() as src,
                manifest.open("w") as dst,
            ):
                for line in src:
                    if recording_group(json.loads(line)["clip_id"]) not in excluded:
                        dst.write(line)
        else:
            shutil.copyfile(inputs["velocity_reference_index"], reference)
            shutil.copyfile(inputs["external_motion_manifest"], manifest)
        original = read(Path(inputs["natural_selection"]))
        selection = [
            row
            for row in original["clips"]
            if recording_group(
                ("lafan1/g1/" if row["data_source"] == "LAFAN1" else "")
                + row["source_id"]
            )
            not in excluded
        ]
        with reference.open("a") as refs, manifest.open("a") as sources:
            for row in read(supplement / "selection.json")["clips"]:
                index = row["motion_index"]
                filename = Path(row["path"]).stem
                if filename != new_names[index]:
                    raise ValueError(f"动作清单顺序不同 {filename}")
                source = row["clip_id"]
                start, end = row["packed_frames"]
                lo, hi = row["cruise_frames"]

                def selected(a, b, phase):
                    return dict(
                        data_source="G1-sim",
                        source_id=source,
                        phase=phase,
                        forward_m_s=row["target_forward_m_s"],
                        source_time_s=[a / 50, b / 50],
                    )

                if "teacher_phases" in row:
                    for interval in row["teacher_phases"]:
                        a, b = interval["frames"]
                        if not 0 <= a < b <= end - start:
                            raise ValueError(f"教师阶段超出原片 {filename} {interval}")
                        entry = selected(a, b, interval["phase"])
                        if interval["phase"] != "持续前行":
                            entry["teacher_lookahead_in_clip"] = True
                        selection.append(entry)
                else:
                    selection.append(selected(lo, hi, "持续前行"))
                    selection.append(selected(round(lo * 0.32), lo, "起步加速"))
                refs.write(
                    json.dumps(dict(index=index + len(kept), start=0, end=end - start))
                    + "\n"
                )
                sources.write(
                    json.dumps(
                        dict(
                            clip_id=source,
                            category="Basic Locomotion Neutral",
                            path=str(supplement / row["path"]),
                            fps=50,
                        )
                    )
                    + "\n"
                )
        write(
            stage / "selection.json", dict(clips=selection, supplement=str(supplement))
        )
        stage.rename(dataset)
    return dataset


def command(
    config,
    envs,
    steps,
    supplement=SUPPLEMENT,
    output=RUN,
    *,
    hand_clearance_weight=0,
    full_body_weight=0,
    straight_line=False,
    save_interval=250,
):
    clips = read(supplement / "selection.json")["clips"]
    gears = sorted({row["target_forward_m_s"] for row in clips})
    transition_matching = any(
        interval["phase"] == "升速"
        for row in clips
        for interval in row.get("teacher_phases", ())
    )
    dataset = prepare(config, supplement, output)
    inputs, shared = config["inputs"], config["shared"]
    inputs.update(
        motion_file=str(dataset / "packed"),
        velocity_reference_index=str(dataset / "velocity-reference.jsonl"),
        external_motion_manifest=str(dataset / "external-motion-manifest.jsonl"),
        natural_selection=str(dataset / "selection.json"),
        natural_speed_bin_edges_m_s=[
            round((a + b) / 2, 3) for a, b in zip(gears, gears[1:])
        ]
        + [0.525],
        natural_speed_bin_sampling_probability=[1 / len(gears)] * len(gears) + [0.05],
    )
    # Normalize over the enabled intervals, including retained faster motion.
    phase = config["phases"][1]
    if transition_matching:
        inputs["transition_matching"] = True
        phase["transition_fraction"] = 0.20
    if any(
        interval["phase"] == "原地停稳"
        for row in clips
        for interval in row.get("teacher_phases", ())
    ):
        phase["parking_fraction"] = 0.30
    phase.update(
        external_families=dict(walk_stop=0.30, combined=0.15, long_zero_turn=0.55),
        long_direction_fraction=dict(
            forward=0.85, reverse=0.05, side=0.05, diagonal=0.05
        ),
        long_forward_gears=gears + [0.75, 1.25, 2.0],
        long_forward_probabilities=[0.90 / len(gears)] * len(gears)
        + [0.04, 0.03, 0.03],
    )
    if straight_line:
        phase["direction_target"].update(
            heading_weight=0.35,
            heading_scale_rad=0.06,
            perpendicular_velocity_weight=0.15,
            perpendicular_velocity_scale_m_s=0.025,
            forward_in_start_frame=True,
            ramp_iterations=75,
            perpendicular="正向直行按初始直线方向计算横向速度，其余平移保留原计算方式",
            formula_density="-0.35*Huber(wrap(yaw-origin_yaw)/0.06)-0.15*Huber(v_perp/0.025)",
        )
    config["phases"][0]["standing_start_comparison"]["forward_m_s"] = gears
    if hand_clearance_weight:
        config["hand_clearance"] = dict(weight=hand_clearance_weight, margin_m=0.010)
    design = output / "run-design.json"
    write(design, config)
    vals = {
        "initialize-from": config["initialize_from"],
        "robot-xml": config["robot_xml"],
        "motion-file": inputs["motion_file"],
        "velocity-reference-index": inputs["velocity_reference_index"],
        "device": shared["device"],
        "num-envs": envs,
        "env.seed": 44,
        "env.sim.mujoco.timestep": shared["physics_dt"],
        "env.decimation": shared["decimation"],
        "env.sim.mujoco.iterations": shared["solver_iterations"],
        "env.sim.mujoco.ls-iterations": shared["solver_ls_iterations"],
        "env.commands.motion.sampling-bin-seconds": 1,
        "runner.sampling-mode": "return",
        "runner.actor-obs": "proprio",
        "runner.history-length": 10,
        "runner.velocity-history-backward-batch-size": 1024,
        "runner.slot-mix.motion": 0.5,
        "runner.slot-mix.velocity": 0.5,
        "runner.latent-bc-weight": 0.15,
        "runner.arm-weight": 0.25,
        "runner.full-body-weight": full_body_weight,
        "runner.navigation-commands": True,
        "runner.mixed-navigation": True,
        "runner.external-motion-manifest": inputs["external_motion_manifest"],
        "runner.external-motion-holdout": inputs["existing_exclusions"],
        "runner.expanded-design": design,
        "runner.expanded-phase": "direction",
        "runner.standing-pose": inputs["standing_pose"],
        "runner.velocity-encoder-only": True,
        "runner.replay-ratio": 16,
        "runner.buffer-size": 1000,
        "runner.max-iterations": steps,
        "runner.save-interval": save_interval,
        "runner.run-name": f"backpack-{output.name}",
    }
    policy = dict(shared["policy"], **{"batch_size": envs})
    for group, settings in (("policy", policy), ("wm", shared["world_model"])):
        vals.update(
            {
                f"runner.{group}.{key.replace('_', '-')}": val
                for key, val in settings.items()
            }
        )
    return [
        config["python"],
        "-u",
        "-m",
        "supermimic.scripts.train",
        "SuperMimic-GenCoord-G1",
        *(word for key, val in vals.items() for word in ("--" + key, str(val))),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--envs", type=int, default=2048)
    parser.add_argument("--steps", type=int, default=750)
    parser.add_argument("--save-interval", type=int, default=250)
    parser.add_argument("--design", type=Path, default=DESIGN)
    parser.add_argument("--supplement", type=Path, default=SUPPLEMENT)
    parser.add_argument("--output", type=Path, default=RUN)
    parser.add_argument("--initialize-from", type=Path, help="接续训练所用的检查点目录")
    parser.add_argument(
        "--straight-line", action="store_true", help="加强起步航向和直线横向速度的约束"
    )
    parser.add_argument(
        "--hand-clearance-weight",
        type=float,
        default=0,
        help="双手与髋外壳的间距损失权重",
    )
    parser.add_argument(
        "--full-body-weight", type=float, default=0,
        help="扩展到腿和腰的参考关节目标损失权重",
    )
    args = parser.parse_args()
    if args.save_interval < 1:
        parser.error("权重导出间隔需为正整数")
    if not np.isfinite(args.hand_clearance_weight) or args.hand_clearance_weight < 0:
        parser.error("双手间距损失权重需为有限非负数")
    if not np.isfinite(args.full_body_weight) or args.full_body_weight < 0:
        parser.error("全身监督权重需为有限非负数")
    cfg = read(args.design)
    if args.initialize_from is not None:
        cfg["initialize_from"] = str(args.initialize_from.resolve(strict=True))
    if not cfg.get("initialize_from"):
        parser.error("速度训练需要指定第一阶段的检查点目录")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    argv = command(
        cfg,
        args.envs,
        args.steps,
        args.supplement.resolve(),
        output,
        hand_clearance_weight=args.hand_clearance_weight,
        full_body_weight=args.full_body_weight,
        straight_line=args.straight_line,
        save_interval=args.save_interval,
    )
    os.chdir(output)
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(cfg["pythonpath"]),
        MUJOCO_GL="egl",
        WANDB_MODE="offline",
        SUPERMIMIC_STAGE_SCRIPT=str(Path(__file__).resolve()),
    )
    os.execve(cfg["python"], argv, env)


if __name__ == "__main__":
    main()
