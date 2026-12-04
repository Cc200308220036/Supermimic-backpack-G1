"""重跑已选动捕配方，复核通过后打包成项目训练格式。"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from retarget import (
    DT,
    GEARS,
    Geometry,
    Simulation,
    cfg,
    checks,
    poses_of,
    quality,
    reference,
    shape,
)
from prepare_slow_walk import pack_dataset, write_candidate, write_json


def initialize():
    global simulation, geometry
    torch.set_num_threads(1)
    simulation = Simulation(Path(cfg["initialize_from"]))
    geometry = Geometry(simulation.names)


def reproduce(row):
    source = row["source"]
    with np.load(source["path"]) as data:
        if data["joint_names"].tolist() != simulation.names:
            raise ValueError(f"关节顺序不同 {source['id']}")
        start, end = source["window"]
        raw = poses_of(data)[start:end].astype(float)
    gear = row["target_m_s"]
    poses, times, synthesis = shape(
        raw,
        gear,
        geometry,
        row["shoulder_open_deg"],
        flattening=row["foot_tilt_flattening"],
        tempo_exponent=row["tempo_exponent"],
        preserve_extension=row.get("preserve_extension", False),
    )
    clip = reference(poses, simulation.names)
    motion = simulation.track(clip)
    measured, middle = quality(geometry, clip, motion, synthesis)
    measured["max_joint_step_deg"] = float(
        np.degrees(abs(np.diff(clip["joint_pos"], axis=0))).max()
    )
    failed = checks(measured, gear)
    if measured["max_joint_step_deg"] > 10:
        failed.append("邻帧关节角")
    if measured["completed"] and min(measured["tracked_arm_correlation"]) < 0.10:
        failed.append("对侧摆臂")
    result = row | dict(
        frames=len(times),
        duration_s=(len(times) - 1) * DT,
        metrics=measured,
        cruise_frames=middle,
        failed_checks=failed,
    )
    return result, clip, motion, times


def build(plan, output):
    rows = json.loads(plan.read_text())
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as folder:
        stage = Path(folder)
        batch = stage / "batch"
        batch.mkdir()
        report = dict(checkpoint=cfg["initialize_from"], runs=[])
        with ProcessPoolExecutor(max_workers=4, initializer=initialize) as workers:
            for result, clip, motion, times in workers.map(reproduce, rows):
                report["runs"].append(result)
                if not result["failed_checks"]:
                    write_candidate(batch, result, clip, motion, times)
                print(result["clip_id"], result["failed_checks"], flush=True)
        selected = [r for r in report["runs"] if not r["failed_checks"]]
        if missing := (set(GEARS) - {r["target_m_s"] for r in selected}):
            raise ValueError(f"缺少通过复核的速度档 {sorted(missing)}")
        packed = stage / output.name
        pack_dataset(batch, packed, report, selected)
        keys = {r["clip_id"] for r in selected}
        write_json(packed / "recipes.json", [r for r in rows if r["clip_id"] in keys])
        packed.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipes", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.recipes, args.output)
