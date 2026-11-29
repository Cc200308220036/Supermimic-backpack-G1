"""Verify deployment files and compare ONNX CPU output against real Warp rollout inputs."""

import argparse
import json
from pathlib import Path

import numpy as np

from deploy.bundle import actor_session, load_scene, read_bundle


def check(root):
    config, manifest = read_bundle(root)
    model = load_scene(root, config)
    for row in config["control"]["joints"]:
        name = f"robot/{row['joint_name']}"
        joint = model.joint(name)
        actuator = model.actuator(row["actuator_name"])
        assert (int(joint.qposadr[0]), int(joint.dofadr[0]), actuator.id) == (
            row["qpos_index"], row["qvel_index"], row["actuator_ctrl_index"])
        assert model.actuator_trnid[actuator.id, 0] == joint.id
    session = actor_session(root)
    assert {arg.name: arg.shape for arg in session.get_inputs()} == config["inputs"]
    assert {arg.name: arg.shape for arg in session.get_outputs()} == config["output"]
    assert all(arg.type == "tensor(float)" for arg in session.get_inputs() + session.get_outputs())
    with np.load(root / "parity/actor_io.npz", allow_pickle=False) as parity:
        actual = np.concatenate([session.run(["actions"], {"history": h[None], "goal": g[None]})[0]
                                 for h, g in zip(parity["history"], parity["goal"], strict=True)])
        assert np.isfinite(actual).all()
        comparisons = {}
        for expected in ("gpu_actions", "cpu_actions"):
            np.testing.assert_allclose(actual, parity[expected], rtol=config["parity"]["rtol"],
                                       atol=config["parity"]["atol"])
            error = np.abs(actual - parity[expected])
            comparisons[expected] = {"max_abs": float(error.max()), "p95_abs": float(np.quantile(error, 0.95))}
        steps = parity["step"].tolist()
    return {"schema": manifest["schema"], "verified_files": len(manifest["files"]),
            "actor_sha256": manifest["actor_sha256"], "providers": session.get_providers(),
            "steps": steps, "actions_per_step": model.nu, "motions": len(config["motions"]),
            "tolerances": {k: config["parity"][k] for k in ("atol", "rtol")}, "comparisons": comparisons}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    result = json.dumps(check(args.bundle.resolve(strict=True)), indent=2) + "\n"
    if args.report is not None:
        with args.report.open("x") as report:
            report.write(result)
    print(result, end="")


if __name__ == "__main__":
    main()
