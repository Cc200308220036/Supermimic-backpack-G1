"""复测原有的 48 段动作跟踪任务，查看共享解码器的动作完成情况。"""
from collections import Counter
from dataclasses import replace
import json
import math

import torch

from evaluate_controls import OUT, checkpoints
from evaluation.fs3_rollout import BatchRecorder, paper_startup_conditions, rollouts, set_startup_conditions
from evaluation.official_velocity_checkpoints import write_report
from supermimic.runners.run_config import load_runner_cfg
from supermimic.runners.supermimic_runner import SuperMimicRunner
from supermimic.scripts.train_utils import create_env, setup_device
from training.backpack_task import TASK_ID
from training.p4_config import make_env_cfg
from pathlib import Path


def main():
    paths=checkpoints()
    protocol=json.loads((OUT.parents[2]/"official-48-motion-comparison/conditions.json").read_text())
    clips=json.loads(Path(protocol["clips"]).read_text())
    assert Counter(c["task"] for c in clips)==protocol["clip_counts"]
    cfg=load_runner_cfg({"runner_cfg":json.loads((paths["起始权重"]/"metadata.json").read_text())["runner"]})
    cfg=replace(cfg,slot_mix={"motion":1.0,"velocity":0.0},sampling_mode="start")
    timer=math.nextafter(max(c["ordinary_limit_control_steps"] for c in clips)*.02,0.0)
    envcfg=make_env_cfg({"robot_xml":"../g1_backpack_mjlab/xmls/g1.xml","seed":42,
        "mujoco_solver":protocol["mujoco_solver"],"motion_sampling_mode":"start"},
        clips,episode_length_s=timer,recorder=BatchRecorder)
    torch.set_num_threads(2)
    device=setup_device("cuda:0")
    env=create_env(envcfg,len(clips),device)
    results={}
    try:
        set_startup_conditions(env.unwrapped,paper_startup_conditions(env.unwrapped))
        runner=SuperMimicRunner(env,cfg,TASK_ID,registry_name=None,device=device)
        for label,path in paths.items():
            runner.policy_learner.actor.load_state_dict(torch.load(path/"actor.pt",map_location="cpu",weights_only=True))
            traces,_=rollouts(runner,clips)
            cases=[]
            for clip,trace in zip(clips,traces,strict=True):
                terms=trace[-1]["termination_terms"]
                done=bool(terms["motion_end"] and sum(terms.values())==1)
                cases.append(dict(clip=clip["clip_id"],task=clip["task"],finished=done,steps=len(trace),
                    score=sum(r["reward_real"] for r in trace)/(runner.wm_env.max_step_reward*clip["frames"])))
            results[label]=cases
            write_report(OUT/"motion.json",results)
            print(label,sum(r["finished"] for r in cases),len(cases),flush=True)
            del traces
    finally:
        env.close()


if __name__=="__main__":
    main()
