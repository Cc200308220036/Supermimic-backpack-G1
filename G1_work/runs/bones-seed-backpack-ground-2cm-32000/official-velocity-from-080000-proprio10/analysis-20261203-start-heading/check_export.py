"""用已录制状态比较导出模型与原始模型的动作输出。"""
import json
from types import SimpleNamespace
import numpy as np
import torch
import mujoco
from analyze_assets import OUT, gait, write
from replay_cruise import weights
from supermimic.representations import GenCoordRepresentation
from supermimic.runners.run_config import load_runner_cfg
from supermimic.runners.supermimic_runner import build_actor
from supermimic.tasks.task_spec import build_actor_obs_td


def main():
    torch.set_num_threads(1)
    model,c,_=gait.scene()
    path=weights()["heading10000"]
    cfg=load_runner_cfg({"runner_cfg":json.loads((path/"metadata.json").read_text())["runner"]})
    wm=SimpleNamespace(representation=GenCoordRepresentation(model.nu,torch.tensor(c.offset)),
        num_actions=model.nu,num_goals=c.layout["env_goal_dim"])
    actor=build_actor(cfg,wm,"cpu").eval()
    actor.load_state_dict(torch.load(path/"actor.pt",map_location="cpu",weights_only=True),strict=True)
    actor.set_slot_mix({"velocity":1.0})
    raw=np.load(OUT/"latest-native-detail.npz")
    d=mujoco.MjData(model)
    rows=[]
    with torch.inference_mode():
        for k in [0,5,75,100,125,275,300,325,750]:
            history=[]
            for f in np.clip(np.arange(k-9,k+1),0,None):
                d.qpos[:]=raw["qpos"][f];d.qvel[:]=raw["qvel"][f]
                mujoco.mj_forward(model,d)
                last=raw["action"][f-1] if f else np.zeros(29)
                history.append(c.sensor(d,gait.rotation(d.qpos[3:7]),last))
            obs=build_actor_obs_td({"velocity":torch.from_numpy(raw["goals"][k:k+1])},torch.tensor(np.array(history)[None]))
            actual=actor(obs).numpy()[0]
            error=float(np.max(abs(actual-raw["action"][k])))
            np.testing.assert_allclose(actual,raw["action"][k],atol=2e-5,rtol=2e-5)
            rows.append(dict(time_s=k*.02,max_action_difference=error))
    write("export-comparison.json",rows)
    print("最大动作差",max(r["max_action_difference"] for r in rows),flush=True)


if __name__=="__main__":main()
