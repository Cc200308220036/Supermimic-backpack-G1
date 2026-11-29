"""Export a verified checkpoint as a portable Actor, scene and reference set."""

import argparse
import copy
import json
import shutil
import tempfile
from pathlib import Path
from xml.etree import ElementTree as ET

from training.p4_config import ROOT, RUNS, configure_process, put_json


def write_scene(root, spec, robot_xml):
    tree = ET.fromstring(spec.to_xml())
    scene = root / "scene"
    (scene / "assets").mkdir(parents=True)
    for compiler in tree.iter("compiler"):
        for name in ("assetdir", "meshdir", "texturedir"):
            compiler.attrib.pop(name, None)
    assets = {path.name: path for path in robot_xml.parent.rglob("*") if path.is_file()}
    for node in tree.iter():
        if "file" not in node.attrib:
            continue
        original = node.attrib["file"]
        name = Path(original).name
        target = scene / "assets" / name
        if original in spec.assets:
            target.write_bytes(spec.assets[original])
        else:
            shutil.copyfile(assets[name], target)
        node.set("file", f"assets/{name}")
    ET.ElementTree(tree).write(scene / "scene.xml", encoding="utf-8")


def export(checkpoint, output, *, protocol_path=None, evaluation_set=None, regression_set=None):
    import numpy as np
    import onnx
    import torch

    from deploy.bundle import load_scene, sha256
    from evaluation.backpack_rollout import physical_episode
    from evaluation.evaluate_motion import PROTOCOL, eval_inputs, evaluation_protocol, validate_reference_window
    from training.check_checkpoint import loaded_checkpoint, read_checkpoint

    class MotionActor(torch.nn.Module):
        def __init__(self, actor):
            super().__init__()
            self.obs_normalizer = actor.obs_normalizer
            self.goal_normalizer = actor.goal_normalizers["motion"]
            self.encoder = actor.encoders["motion"]
            self.decoder = actor.decoder

        def forward(self, history, goal):
            latent = torch.tanh(self.encoder(self.goal_normalizer(goal)))
            history = self.obs_normalizer(history).flatten(start_dim=1)
            return self.decoder(torch.cat((latent, history), dim=-1))

    saved = read_checkpoint(checkpoint)
    protocol = evaluation_protocol(saved, protocol_path)
    clips = eval_inputs(saved["config"], "full", evaluation_set)
    first = next(clip for clip in clips if clip["clip_id"] == protocol["first_walk"])
    validate_reference_window(protocol, clips)
    parity_dir = output / "parity"
    parity_dir.mkdir()
    with loaded_checkpoint(checkpoint, parity_dir, eval_clips=clips, seed=protocol["seed"],
                           episode_length_s=protocol["episode_limit_s"]) as (runner, meta):
        env = runner.env.unwrapped
        model = env.sim.mj_model
        robot = env.scene["robot"]
        assert meta["runner"]["slot_mix"] == {"motion": 1.0, "velocity": 0.0}
        actor = runner.policy_learner.actor.eval()
        runner._representation._proprio_noise_bounds.zero_()
        layout = meta["layout"]
        # Trace actual Actor inputs at the first, early, mid-gait and final controls.
        samples = []
        indices = {0, 1, 5, 10, 25, 50, 100, 200, 300, first["frames"] - 1}

        def capture(step, actor_input, action):
            if step in indices:
                samples.append((step, actor_input["history"].cpu(),
                                actor_input["goal_motion"].cpu(), action.cpu()))

        episode = physical_episode(runner, env.max_episode_length, frame=first["start"], capture_actor=capture)
        if len(samples) != len(indices) or not episode["reached_clip_end_without_failure"] or episode["time_out"]:
            raise RuntimeError("Export parity requires a complete GPU physical pilot")
        steps, histories, goals, gpu_actions = zip(*samples, strict=True)
        histories = torch.cat(histories)
        goals = torch.cat(goals)
        gpu_actions = torch.cat(gpu_actions)
        module = copy.deepcopy(MotionActor(actor)).cpu().eval()
        rtol, atol = 1e-4, 3e-5
        with torch.inference_mode():
            cpu_actions = module(histories, goals)
            torch.testing.assert_close(cpu_actions, gpu_actions, rtol=rtol, atol=atol)
        onnx_path = output / "policy_motion.onnx"
        torch.onnx.export(module, (histories[:1], goals[:1]), str(onnx_path), dynamo=False,
                          opset_version=18, input_names=["history", "goal"], output_names=["actions"])
        onnx.checker.check_model(str(onnx_path), full_check=True)
        records = episode["records"]
        np.savez_compressed(parity_dir / "actor_io.npz", step=steps, history=histories.numpy(),
                            goal=goals.numpy(), gpu_actions=gpu_actions.numpy(), cpu_actions=cpu_actions.numpy())
        np.savez_compressed(parity_dir / "warp_pilot.npz", before_qpos=[r["before_qpos"] for r in records],
                            before_state=[r["before_full_state"] for r in records],
                            proprio=[r["before_proprio"] for r in records],
                            after_qpos=[r["after_qpos"] for r in records],
                            actions=[r["raw_action"] for r in records],
                            targets=[r["joint_pos_target"] for r in records])

        write_scene(output, env.scene.spec, (ROOT / saved["config"]["robot_xml"]).resolve())
        control = json.loads((ROOT / saved["config"]["control_manifest"]).read_text())
        options = {key: getattr(model.opt, key) for key in (
            "timestep", "integrator", "impratio", "cone", "jacobian", "solver", "iterations",
            "tolerance", "ls_iterations", "ls_tolerance", "ccd_iterations", "disableflags", "enableflags")}
        options["gravity"] = model.opt.gravity.tolist()
        # MuJoCo writes XML floats to limited precision. Preserve the compiled
        # parameters that affect dynamics, then apply the actual Warp startup draws.
        fields = {key: getattr(model, key).tolist() for key in (
            "qpos0", "body_pos", "body_quat", "body_mass", "body_inertia", "body_iquat",
            "jnt_pos", "jnt_axis", "jnt_range", "jnt_stiffness", "jnt_solref", "jnt_solimp",
            "dof_armature", "dof_damping", "dof_frictionloss", "dof_solref", "dof_solimp",
            "geom_pos", "geom_quat", "geom_size", "geom_solref", "geom_solimp", "geom_margin", "geom_gap",
            "actuator_gainprm", "actuator_biasprm", "actuator_forcerange", "actuator_ctrlrange", "actuator_gear",
        )}
        fields.update({key: getattr(env.sim.wp_model, key).numpy()[0].tolist()
                       for key in ("geom_friction", "body_ipos")})
        joints = control["joints"]
        offsets = [j["nominal_action_offset_rad"] for j in joints]
        assert offsets == layout["action_offset"]
        assert [j["action_scale_rad"] for j in joints] == layout["action_scale"]
        config = {
            "task": meta["task_id"], "protocol": protocol, "layout": layout, "control": control,
            "physics_options": options, "startup_model_fields": fields,
            "termination": {name: meta["env"]["terminations"][name]["params"]["threshold"]
                            for name in ("anchor_pos", "anchor_ori")},
            "encoder_bias_rad": robot.data.encoder_bias[0].tolist(),
            "default_joint_position_rad": robot.data.default_joint_pos[0].tolist(),
            "default_joint_velocity_rad_s": robot.data.default_joint_vel[0].tolist(),
            "history_layout": "time-major oldest to newest; reset repeats first physical sample",
            "goal_layout": "10 [joint_pos, joint_vel] records followed by 10 relative root rotations; row-major first 2 columns",
            "inputs": {"history": [1, layout["history_length"], layout["sensor_dim"]],
                       "goal": [1, layout["actor_goal_dim"]]},
            "output": {"actions": [1, len(joints)]}, "normalization": "in_graph", "dtype": "float32",
            "parity": {"rtol": rtol, "atol": atol, "samples": len(steps),
                       "gpu_vs_cpu_max_abs": float((gpu_actions - cpu_actions).abs().max())},
        }
        restored = load_scene(output, config)
        for key in ("qpos0", "body_mass", "body_inertia", "jnt_qposadr", "jnt_dofadr", "geom_type",
                    "geom_contype", "geom_conaffinity", "actuator_trnid", "actuator_gainprm",
                    "actuator_biasprm", "actuator_forcerange", "dof_armature", "jnt_range"):
            np.testing.assert_allclose(getattr(restored, key), getattr(model, key), rtol=3e-6, atol=3e-7,
                                       err_msg=f"Portable scene field {key}")

    (output / "motions").mkdir()
    motion_keys = ("root_pos_w", "root_quat_w", "root_lin_vel_w", "root_ang_vel_w", "joint_pos", "joint_vel", "fps")
    config["motions"] = []
    if regression_set is not None:
        regression = eval_inputs(saved["config"], "full", regression_set)
        by_id = {clip["clip_id"]: clip for clip in clips}
        if any(by_id[clip["clip_id"]]["sha256"] != clip["sha256"] for clip in regression):
            raise ValueError("Regression references differ from the deployed references")
        config["regression"] = {"clip_ids": [clip["clip_id"] for clip in regression],
                                "protocol": evaluation_protocol(saved, PROTOCOL)}
    for clip in clips:
        filename = f"motions/{clip['clip_id']}.npz"
        with np.load(clip["path"], allow_pickle=False) as data:
            np.savez_compressed(output / filename, **{key: data[key] for key in motion_keys})
        config["motions"].append({k: clip[k] for k in ("clip_id", "split", "category", "frames", "fps")}
                                 | {"file": filename, "source_sha256": clip["sha256"]})
    put_json(output / "deploy_config.json", config)
    manifest = {"schema": "g1-backpack-motion-fp32-v1", "checkpoint": str(checkpoint.relative_to(ROOT)),
                "actor_sha256": sha256(checkpoint / "actor.pt"), "data_revision": meta["inputs"]["revision"],
                "upstream": meta["versions"]["upstream"], "files": {}}
    for path in sorted(p for p in output.rglob("*") if p.is_file()):
        manifest["files"][path.relative_to(output).as_posix()] = {"bytes": path.stat().st_size, "sha256": sha256(path)}
    put_json(output / "manifest.json", manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--evaluation-set", type=Path)
    parser.add_argument("--regression-set", type=Path)
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve(strict=True)
    output = args.output.resolve()
    if not checkpoint.is_relative_to(RUNS) or checkpoint.parent.name != "checkpoints":
        parser.error("Expected a checkpoint in G1_work/runs")
    if not output.is_relative_to(ROOT / "artifacts") or output.exists():
        parser.error("Expected a new output directory in G1_work/artifacts")
    output.parent.mkdir(parents=True, exist_ok=True)
    run = checkpoint.parent.parent
    log_dir = run / f"export-{output.name}"
    log_dir.mkdir(exist_ok=True)
    configure_process(log_dir, warp_cache=run / "warp-cache", compiler_cache=run / "evaluation-cache")
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        draft = Path(temp) / "bundle"
        draft.mkdir()
        export(checkpoint, draft, protocol_path=args.protocol, evaluation_set=args.evaluation_set,
               regression_set=args.regression_set)
        draft.rename(output)
    print(f"Published {output}")


if __name__ == "__main__":
    main()
