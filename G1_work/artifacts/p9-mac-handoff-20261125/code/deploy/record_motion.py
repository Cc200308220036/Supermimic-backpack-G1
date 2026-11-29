"""Record side-by-side physical and reference poses with the native Mac renderer."""

import os
import subprocess
import tempfile
from pathlib import Path

import mujoco
import numpy as np

from deploy.bundle import sha256


def record(path, model, physical, reference, fps, policy_dt):
    stride = round(1 / (fps * policy_dt))
    if not np.isclose(stride * fps * policy_dt, 1):
        raise ValueError("Video frame period must be a multiple of the control period")
    indices = list(range(0, len(physical), stride))
    if indices[-1] != len(physical) - 1:
        indices.append(len(physical) - 1)
    width, height = 560, 416
    camera = mujoco.MjvCamera()
    center = (reference[:, :2].min(axis=0) + reference[:, :2].max(axis=0)) / 2
    camera.lookat[:] = (*center, 0.65)
    camera.distance = max(2.8, 1.5 + 1.17 * float(np.ptp(reference[:, :2], axis=0).max()))
    camera.azimuth, camera.elevation = 135, -11
    states = [mujoco.MjData(model), mujoco.MjData(model)]
    with tempfile.TemporaryDirectory(dir=path.parent) as temp, mujoco.Renderer(model, height=height, width=width) as renderer:
        executable = Path(temp) / "encode"
        source = Path(__file__).with_name("encode_motion.swift")
        env = dict(os.environ, CLANG_MODULE_CACHE_PATH=str(Path(temp) / "modules"))
        subprocess.run(["/usr/bin/swiftc", "-O", str(source), "-o", str(executable)], check=True, env=env)
        staged = Path(temp) / "motion.mp4"
        with subprocess.Popen([str(executable), str(staged), str(width * 2), str(height), str(fps)], stdin=subprocess.PIPE) as encoder:
            for step in indices:
                pixels = []
                for state, pose in zip(states, (physical[step], reference[min(step, len(reference) - 1)]), strict=True):
                    state.qpos[:] = pose
                    mujoco.mj_forward(model, state)
                    renderer.update_scene(state, camera)
                    pixels.append(renderer.render())
                encoder.stdin.write(np.concatenate(pixels, axis=1).tobytes())
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("macOS movie encoding failed")
        staged.rename(path)
    return {"file": path.name, "sha256": sha256(path), "fps": fps, "frames": len(indices),
            "physics_seconds": (len(physical) - 1) * policy_dt, "size_px": [width * 2, height],
            "panels": ["native MuJoCo closed loop", "kinematic reference"],
            "camera": {"lookat": camera.lookat.tolist(), "distance": camera.distance,
                       "azimuth": camera.azimuth, "elevation": camera.elevation}}
