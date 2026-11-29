"""Verify an exported P9 bundle with the ONNX reference backend on the 5090 host."""

import argparse
import json
from pathlib import Path

import numpy as np
from onnx.reference import ReferenceEvaluator

from deploy.bundle import load_scene, read_bundle
from deploy.run_motion import MotionController, Reference
from evaluation.evaluate_motion import summarize


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("bundle", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--full", action="store_true")
args = parser.parse_args()
config, manifest = read_bundle(args.bundle)
model = load_scene(args.bundle, config)
session = ReferenceEvaluator(str(args.bundle / "policy_motion.onnx"))
pilot = config["protocol"]["first_walk"]
long_clip = config["protocol"]["reference"]["clip_id"]
with np.load(args.bundle / "parity/actor_io.npz", allow_pickle=False) as data:
    actions = np.concatenate([
        session.run(["actions"], {"history": h[None], "goal": g[None]})[0]
        for h, g in zip(data["history"], data["goal"], strict=True)
    ])
    np.testing.assert_allclose(actions, data["gpu_actions"], rtol=config["parity"]["rtol"],
                               atol=config["parity"]["atol"])
    delta = np.abs(actions - data["gpu_actions"])
    action_parity = {"samples": len(actions), "max_abs": float(delta.max()), "p95_abs": float(np.quantile(delta, 0.95))}

controller = MotionController(args.bundle, config, model, session)
by_id = {clip["clip_id"]: clip for clip in config["motions"]}
input_parity = controller.check_warp_inputs(Reference(args.bundle, by_id[pilot], config["layout"]))
rows = []
regression = config["regression"]
legacy = set(regression["clip_ids"])
for clip in config["motions"]:
    name = clip["clip_id"]
    if args.full or name in {pilot, long_clip}:
        protocol = regression["protocol"] if name in legacy else config["protocol"]
        controller.config = {**config, "protocol": protocol}
        result, _ = controller.episode(Reference(args.bundle, clip, config["layout"]), clip)
        rows.append(result)
        print(name, result["steps"], result["termination"], result["pelvis_mean_m"], flush=True)

with args.output.open("x") as stream:
    json.dump({
        "platform": "Linux, native MuJoCo, ONNX ReferenceEvaluator", "checkpoint": manifest["checkpoint"],
        "verified_files": len(manifest["files"]), "action_parity": action_parity, "input_parity": input_parity,
        "original": summarize([row for row in rows if row["clip_id"] in legacy], regression["protocol"]),
        "added": [row for row in rows if row["clip_id"] not in legacy],
    }, stream, indent=2, allow_nan=False)
    stream.write("\n")
