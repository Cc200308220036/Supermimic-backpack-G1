"""在相同的 48 段参考动作上比较本次续训的动作分支。"""

from collections import Counter
from dataclasses import replace
import json
import math
from pathlib import Path

import torch

from deploy.play_official_comparison import use_official_sources


def main():
    use_official_sources()
    from evaluation.fs3_rollout import BatchRecorder, paper_startup_conditions, rollouts, set_startup_conditions
    from evaluation.official_velocity_checkpoints import write_report
    from supermimic.runners.run_config import load_runner_cfg
    from supermimic.runners.supermimic_runner import SuperMimicRunner
    from supermimic.scripts.train_utils import create_env, setup_device
    from training.backpack_task import TASK_ID
    from training.p4_config import make_env_cfg

    out = Path(__file__).resolve().parent
    grid = json.loads((out / "velocity-grid.json").read_text())
    assert grid["complete"] and len(grid["results"]) == 20
    protocol = json.loads((out.parents[2] / "official-48-motion-comparison/conditions.json").read_text())
    clips = json.loads(Path(protocol["clips"]).read_text())
    assert Counter(c["task"] for c in clips) == protocol["clip_counts"]
    first = Path(grid["results"][0]["actor"]).with_name("metadata.json")
    cfg = load_runner_cfg({"runner_cfg": json.loads(first.read_text())["runner"]})
    assert cfg.actor_obs == "proprio" and cfg.history_length == 10 and cfg.velocity_history_encoder
    cfg = replace(cfg, slot_mix={"motion": 1.0, "velocity": 0.0}, sampling_mode="start")
    dt = protocol["control_step_s"]
    env_cfg = make_env_cfg(
        {"robot_xml": "../g1_backpack_mjlab/xmls/g1.xml", "seed": grid["seed"],
         "mujoco_solver": protocol["mujoco_solver"], "motion_sampling_mode": "start"},
        clips, episode_length_s=math.nextafter(max(c["ordinary_limit_control_steps"] for c in clips) * dt, 0.0),
        recorder=BatchRecorder,
    )
    torch.set_num_threads(2)
    device = setup_device("cuda:0")
    base = create_env(env_cfg, len(clips), device)
    report = {"clips": protocol["clips"], "clip_counts": protocol["clip_counts"], "seed": grid["seed"],
              "control_step_s": dt, "results": [], "complete": False}
    try:
        set_startup_conditions(base.unwrapped, paper_startup_conditions(base.unwrapped))
        runner = SuperMimicRunner(base, cfg, TASK_ID, registry_name=None, device=device)
        ceiling = runner.wm_env.max_step_reward
        assert math.isclose(ceiling, protocol["maximum_reward_per_step"])
        for item in grid["results"]:
            weights = torch.load(item["actor"], map_location="cpu", weights_only=True)
            runner.policy_learner.actor.load_state_dict(weights)
            traces, _ = rollouts(runner, clips)
            cases = []
            for clip, trace in zip(clips, traces, strict=True):
                terms = trace[-1]["termination_terms"]
                complete = terms["motion_end"] and sum(terms.values()) == 1
                if complete:
                    assert len(trace) == clip["frames"]
                cases.append({"clip_id": clip["clip_id"], "task": clip["task"], "complete": complete,
                              "steps": len(trace), "frames": clip["frames"], "termination": terms,
                              "return": sum(r["reward_real"] for r in trace) / (ceiling * clip["frames"])})
            groups = {}
            for task in protocol["clip_counts"]:
                rows = [c for c in cases if c["task"] == task]
                groups[task] = {"complete": sum(c["complete"] for c in rows), "total": len(rows),
                                "return": sum(c["return"] for c in rows) / len(rows)}
            result = {"continuation_steps": item["continuation_steps"], "completed": sum(c["complete"] for c in cases),
                      "equal_weight_return": sum(g["return"] for g in groups.values()) / len(groups),
                      "groups": groups, "cases": cases}
            report["results"].append(result)
            write_report(out / "motion.json", report)
            print(f"{result['continuation_steps']:6} | 完成 {result['completed']}/48 | 四类平均回报 {result['equal_weight_return']:.5f}", flush=True)
            del traces
        report["complete"] = True
        write_report(out / "motion.json", report)
    finally:
        base.close()


if __name__ == "__main__":
    main()
