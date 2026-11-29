"""Cross-check weight transfer using the feet's vertical contact forces."""

import json
from pathlib import Path
import sys

import mujoco
import numpy as np
from mjlab.scene import Scene
import torch

from deploy.native_actor import NativeMotionController
from deploy.run_motion import Reference
from evaluate import OUTPUT, TRAIN, landmarks
from press_buttons import controller_config
from training.fs2_capacity import read_checkpoint_metadata
from training.p4_config import make_env_cfg, put_json


def measure(controller, reference, clip):
    model = controller.model
    com, feet, _ = landmarks(model, reference.pose)
    axis = feet[0, 0, :2] - feet[0, 1, :2]
    axis /= np.linalg.norm(axis)
    target = com[:, :2] @ axis
    low, high = np.quantile(target, [0.2, 0.8])
    measured = []

    def observe(data, _step, ref, _action, _flags):
        loads = np.zeros(2)
        force = np.empty(6)
        for i in range(data.ncon):
            contact = data.contact[i]
            pair = set(map(int, contact.geom))
            if not pair.intersection(controller.ground_geoms):
                continue
            for side, geoms in enumerate(controller.foot_geoms):
                if pair.intersection(geoms):
                    mujoco.mj_contactForce(model, data, i, force)
                    vertical = contact.frame.reshape(3, 3)[:, 2] @ force[:3]
                    loads[side] += abs(vertical)
        measured.append((target[ref], *loads))

    result, _ = controller.episode(reference, clip, on_state=observe)
    measured = np.asarray(measured)
    valid = measured[:, 1:].sum(axis=1) > 1.0
    measured = measured[valid]
    left_fraction = measured[:, 1] / measured[:, 1:].sum(axis=1)
    low_phase = left_fraction[measured[:, 0] <= low]
    high_phase = left_fraction[measured[:, 0] >= high]
    lo = float(low_phase.mean()) if low_phase.size else None
    hi = float(high_phase.mean()) if high_phase.size else None
    return {
        "clip_id": clip["clip_id"], "complete": result["complete"],
        "both_feet_loaded_rate": float((measured[:, 1:] > 1.0).all(axis=1).mean()),
        "left_load_fraction_in_right_reference_phase": lo,
        "left_load_fraction_in_left_reference_phase": hi,
        "left_load_fraction_change": hi - lo if lo is not None and hi is not None else None,
    }


def main(rounds):
    torch.set_num_threads(2)
    metadata = read_checkpoint_metadata(TRAIN / f"checkpoints/iter-{rounds[0]-1:06d}")
    clips = [dict(row, file=row["path"], split="training")
             for row in json.loads((OUTPUT / "tracking/clips.json").read_text())
             if row["task"] == "weight_shift"]
    cfg = make_env_cfg(metadata["config"], clips)
    model = Scene(cfg.scene, "cpu").compile()
    cfg.sim.mujoco.apply(model)
    for i in range(model.ngeom):
        if model.geom(i).name.startswith(("robot/left_foot", "robot/right_foot")):
            model.geom_friction[i, 0] = 1.0
    config = controller_config(metadata, model, clips)
    refs = [Reference(Path("/"), clip, metadata["layout"]) for clip in clips]
    report = []
    for number in rounds:
        controller = NativeMotionController.from_checkpoint(
            OUTPUT, config, model, TRAIN / f"checkpoints/iter-{number-1:06d}", metadata["config"]["device"]
        )
        results = [measure(controller, ref, clip) for ref, clip in zip(refs, clips, strict=True)]
        report.append({"round": number, "clips": results})
    put_json(OUTPUT / "recheck-shift-load.json", report)


if __name__ == "__main__":
    main([int(arg) for arg in sys.argv[1:]])
