"""Read the portable G1 motion policy and its versioned physical scene."""

import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_bundle(root):
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest["schema"] != "g1-backpack-motion-fp32-v1":
        raise ValueError("Unexpected G1 deployment schema")
    for name, record in manifest["files"].items():
        path = (root / name).resolve(strict=True)
        if not path.is_relative_to(root.resolve()) or path.stat().st_size != record["bytes"] or sha256(path) != record["sha256"]:
            raise ValueError(f"Deployment file failed verification: {name}")
    return json.loads((root / "deploy_config.json").read_text()), manifest


def load_scene(root: Path, config):
    model = mujoco.MjModel.from_xml_path(str(root / "scene/scene.xml"))
    for name, value in config["physics_options"].items():
        if name == "gravity":
            model.opt.gravity[:] = value
        else:
            setattr(model.opt, name, value)
    for name, value in config["startup_model_fields"].items():
        getattr(model, name)[:] = value
    mujoco.mj_setConst(model, mujoco.MjData(model))
    disabled = (mujoco.mjtDisableBit.mjDSBL_GRAVITY | mujoco.mjtDisableBit.mjDSBL_CONTACT
                | mujoco.mjtDisableBit.mjDSBL_CONSTRAINT | mujoco.mjtDisableBit.mjDSBL_ACTUATION)
    if (model.opt.disableflags & disabled or not np.allclose(model.opt.gravity, [0., 0., -9.81])
            or (model.nq, model.nv, model.nu) != (36, 35, 29)):
        raise ValueError("Compiled deployment physics does not match the G1 contract")
    payload = config["control"]["payload"]
    body = model.body(payload["body"])
    np.testing.assert_allclose(body.mass, payload["mass_kg"], rtol=1e-6)
    np.testing.assert_allclose(body.inertia, payload["principal_inertia_kg_m2"], rtol=1e-6)
    return model


def actor_session(root):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(root / "policy_motion.onnx"), sess_options=options,
                                providers=["CPUExecutionProvider"])
