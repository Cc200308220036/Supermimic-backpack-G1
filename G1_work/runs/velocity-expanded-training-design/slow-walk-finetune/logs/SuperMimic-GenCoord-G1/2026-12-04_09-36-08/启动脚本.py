"""将新慢走参考加入原训练库，沿用项目速度编码器补训入口。"""

import argparse
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np

RUN = Path(__file__).resolve().parent
WORK = RUN.parents[2]
SUPPLEMENT = WORK / "data/slow-forward-walk-015-050"
DESIGN = RUN.parent / "training-design.json"
GEARS = [round(i / 100, 2) for i in range(15, 51, 5)]


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def prepare(config):
    inputs = config["inputs"]
    base = Path(inputs["motion_file"])
    added = SUPPLEMENT / "packed"
    dataset = RUN / "motions"
    if (dataset / "selection.json").is_file():
        return dataset
    with TemporaryDirectory(dir=RUN) as temp:
        stage = Path(temp) / "motions"
        packed = stage / "packed"
        packed.mkdir(parents=True)
        for name in ("joint_names.json", "fps.npy"):
            if (base / name).read_bytes() != (added / name).read_bytes():
                a, b = ((read(p / name) if name.endswith(".json") else np.load(p / name).item())
                        for p in (base, added))
                if a != b:
                    raise ValueError(f"动作包格式不同 {name}")
            shutil.copyfile(base / name, packed / name)
        names, new_names = (read(p / "motion_names.json") for p in (base, added))
        ends, new_ends = (np.load(p / "motion_ends.npy") for p in (base, added))
        n, m = int(ends[-1]), int(new_ends[-1])
        for field in sorted(base.glob("*.npy")):
            if field.name in ("motion_ends.npy", "fps.npy"):
                continue
            old = np.load(field, mmap_mode="r")
            new = np.load(added / field.name, mmap_mode="r")
            if old.dtype != new.dtype or old.shape[1:] != new.shape[1:]:
                raise ValueError(f"动作数组格式不同 {field.name}")
            combined = np.lib.format.open_memmap(packed / field.name, mode="w+", dtype=old.dtype,
                                                    shape=(n + m, *old.shape[1:]))
            combined[:n], combined[n:] = old, new
            combined.flush()
            np.testing.assert_array_equal(combined[n:], new)
        write(packed / "motion_names.json", names + new_names)
        np.save(packed / "motion_ends.npy", np.r_[ends, n + new_ends])

        reference = stage / "velocity-reference.jsonl"
        manifest = stage / "external-motion-manifest.jsonl"
        shutil.copyfile(inputs["velocity_reference_index"], reference)
        shutil.copyfile(inputs["external_motion_manifest"], manifest)
        original = read(Path(inputs["natural_selection"]))
        selection = list(original["clips"])
        with reference.open("a") as refs, manifest.open("a") as sources:
            for row in read(SUPPLEMENT / "selection.json")["clips"]:
                index = row["motion_index"]
                filename = Path(row["path"]).stem
                if filename != new_names[index]:
                    raise ValueError(f"动作清单顺序不同 {filename}")
                source = row["clip_id"]
                start, end = row["packed_frames"]
                lo, hi = row["cruise_frames"]
                def selected(a, b, phase):
                    return dict(data_source="G1-sim", source_id=source, phase=phase,
                                forward_m_s=row["target_forward_m_s"],
                                source_time_s=[a / 50, b / 50])
                selection.append(selected(lo, hi, "持续前行"))
                # 用原始起步时标对齐手臂监督。持续前行从独立的稳态区间采样。
                selection.append(selected(round(lo * .32), lo, "起步加速"))
                refs.write(json.dumps(dict(index=index + len(names), start=0, end=end - start)) + "\n")
                sources.write(json.dumps(dict(clip_id=source, category="Basic Locomotion Neutral",
                                              path=str(SUPPLEMENT / row["path"]), fps=50)) + "\n")
        write(stage / "selection.json", dict(clips=selection))
        stage.rename(dataset)
    return dataset


def command(config, envs, steps):
    dataset = prepare(config)
    inputs, shared = config["inputs"], config["shared"]
    inputs.update(motion_file=str(dataset / "packed"),
                  velocity_reference_index=str(dataset / "velocity-reference.jsonl"),
                  external_motion_manifest=str(dataset / "external-motion-manifest.jsonl"),
                  natural_selection=str(dataset / "selection.json"),
                  natural_speed_bin_edges_m_s=[.175, .225, .275, .325, .375, .425, .475, .525],
                  natural_speed_bin_sampling_probability=[.125] * 8 + [.05])
    # Normalize over the enabled intervals, including retained faster motion.
    phase = config["phases"][1]
    phase.update(external_families=dict(walk_stop=.30, combined=.15, long_zero_turn=.55),
                 long_direction_fraction=dict(forward=.85, reverse=.05, side=.05, diagonal=.05),
                 long_forward_gears=GEARS + [.75, 1.25, 2.],
                 long_forward_probabilities=[.1125] * 8 + [.04, .03, .03])
    config["phases"][0]["standing_start_comparison"]["forward_m_s"] = GEARS
    design = RUN / "run-design.json"
    write(design, config)
    vals = {
        "initialize-from": config["initialize_from"], "robot-xml": config["robot_xml"],
        "motion-file": inputs["motion_file"], "velocity-reference-index": inputs["velocity_reference_index"],
        "device": shared["device"], "num-envs": envs, "env.seed": 44,
        "env.sim.mujoco.timestep": shared["physics_dt"], "env.decimation": shared["decimation"],
        "env.sim.mujoco.iterations": shared["solver_iterations"], "env.sim.mujoco.ls-iterations": shared["solver_ls_iterations"],
        "env.commands.motion.sampling-bin-seconds": 1,
        "runner.sampling-mode": "return", "runner.actor-obs": "proprio", "runner.history-length": 10,
        "runner.velocity-history-backward-batch-size": 1024, "runner.slot-mix.motion": .5,
        "runner.slot-mix.velocity": .5, "runner.latent-bc-weight": .15, "runner.arm-weight": .25,
        "runner.navigation-commands": True, "runner.mixed-navigation": True,
        "runner.external-motion-manifest": inputs["external_motion_manifest"],
        "runner.external-motion-holdout": inputs["existing_exclusions"],
        "runner.expanded-design": design, "runner.expanded-phase": "direction",
        "runner.standing-pose": inputs["standing_pose"], "runner.velocity-encoder-only": True,
        "runner.replay-ratio": 16, "runner.buffer-size": 1000,
        "runner.max-iterations": steps, "runner.save-interval": 250,
        "runner.run-name": "backpack-slow-walk-finetune",
    }
    policy = dict(shared["policy"], **{"batch_size": envs})
    for group, settings in (("policy", policy), ("wm", shared["world_model"])):
        vals.update({f"runner.{group}.{key.replace('_', '-')}": val for key, val in settings.items()})
    return [config["python"], "-u", "-m", "supermimic.scripts.train", "SuperMimic-GenCoord-G1",
            *(word for key, val in vals.items() for word in ("--" + key, str(val)))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--envs", type=int, default=2048)
    parser.add_argument("--steps", type=int, default=750)
    args = parser.parse_args()
    cfg = read(DESIGN)
    argv = command(cfg, args.envs, args.steps)
    os.chdir(RUN)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(cfg["pythonpath"]),
               MUJOCO_GL="egl", WANDB_MODE="offline", SUPERMIMIC_STAGE_SCRIPT=str(Path(__file__).resolve()))
    os.execve(cfg["python"], argv, env)


if __name__ == "__main__":
    main()
