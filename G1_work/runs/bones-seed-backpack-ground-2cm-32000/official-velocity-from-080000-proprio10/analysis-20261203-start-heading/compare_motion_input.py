"""同一起始姿态下比较动作输入与速度输入的两秒执行结果。"""
import json
from types import SimpleNamespace
import numpy as np
import torch
import mujoco
from analyze_assets import OUT, PACK, EXPERIMENT, gait, write
from replay_cruise import weights
from summarize_detail import geometry
from supermimic.representations import GenCoordRepresentation, _assemble_goal
from supermimic.runners.run_config import load_runner_cfg
from supermimic.runners.supermimic_runner import build_actor
from supermimic.tasks.task_spec import build_actor_obs_td


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    model,c,_=gait.scene()
    path=weights()["heading10000"]
    cfg=load_runner_cfg({"runner_cfg":json.loads((path/"metadata.json").read_text())["runner"]})
    wm=SimpleNamespace(representation=GenCoordRepresentation(model.nu,torch.tensor(c.offset)),
        num_actions=model.nu,num_goals=c.layout["env_goal_dim"])
    actor=build_actor(cfg,wm,"cpu").eval()
    actor.load_state_dict(torch.load(path/"actor.pt",map_location="cpu",weights_only=True),strict=True)
    arr={f.stem:np.load(f,mmap_mode="r") for f in PACK.glob("*.npy")}
    paired=json.loads((EXPERIMENT/"navigation-heading-10000/evaluation/step-010000-posture.json").read_text())["paired"]
    old=np.load(EXPERIMENT/"navigation-heading-10000/evaluation/step-010000-replay.npz")
    output=[];saved={}
    for case in range(3):
        start=paired[case]["start"]
        clip=np.searchsorted(arr["motion_ends"],start,side="right")
        end=int(arr["motion_ends"][clip])
        for mode in ("motion","velocity"):
            actor.set_slot_mix({mode:1.0})
            d=gait.load_start(model,c,arr,start,True)
            history=np.tile(c.sensor(d,gait.rotation(d.qpos[3:7]),np.zeros(29)),(10,1))
            poses=[d.qpos.copy()];actions=[]
            for i in range(100):
                f=start+i
                idx=np.minimum(f+np.arange(10)*5,end-1)
                content=np.concatenate([arr["joint_pos"][idx],arr["joint_vel"][idx]],axis=-1).reshape(1,-1)
                tensor=lambda v:torch.tensor(v,dtype=torch.float32)
                if mode=="motion":
                    _,goal=_assemble_goal(tensor(content),tensor(d.qpos[None,:3]),tensor(d.qpos[None,3:7]),
                        tensor(arr["root_pos_w"][idx][None]),tensor(arr["root_quat_w"][idx][None]))
                else:
                    lo=int(arr["motion_ends"][clip-1]) if clip else 0
                    ix=np.clip(f+np.arange(-12,13),lo,end-1)
                    w,x,y,z=arr["root_quat_w"][ix].T
                    yaw=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
                    vx,vy=arr["root_lin_vel_w"][ix,:2].T
                    goal=tensor(np.stack([np.cos(yaw)*vx+np.sin(yaw)*vy,-np.sin(yaw)*vx+np.cos(yaw)*vy,arr["root_ang_vel_w"][ix,2]],axis=-1).mean(0)[None])
                action=actor(build_actor_obs_td({mode:goal},tensor(history[None]))).numpy()[0]
                d.ctrl[c.ctrl]=c.offset+c.scale*action
                mujoco.mj_step(model,d,nstep=4);mujoco.mj_forward(model,d)
                history[:-1]=history[1:];history[-1]=c.sensor(d,gait.rotation(d.qpos[3:7]),action)
                poses.append(d.qpos.copy());actions.append(action)
            q=np.array(poses)
            ref=old[f"reference{case}"]
            geometry_ref,_,_=geometry(model,ref)
            geometry_model,_,_=geometry(model,q[:-1])
            arm_ids=c.qpos[15:]
            error=np.degrees(q[:100,arm_ids]-ref[:,arm_ids])
            output.append(dict(case=case,mode=mode,source=paired[case]["source"],command_mean=paired[case]["command_mean"],
                first_second_arm_joint_rms_deg=float(np.sqrt((error[:50]**2).mean())),
                first_second_elbow_bend_mae_deg=float(abs(geometry_model[:50,[0,5]]-geometry_ref[:50,[0,5]]).mean()),
                elbow_bend_at_one_second=geometry_model[50,[0,5]].tolist(),
                reference_elbow_bend_at_one_second=geometry_ref[50,[0,5]].tolist(),
                arm_joint_mae_degrees=np.abs(error[:50]).mean(0).tolist(),
                velocity_mode_max_difference_from_existing=float(np.max(abs(q[:100]-old[f"clip{case}"]))) if mode=="velocity" else None))
            saved[f"{mode}{case}"]=q
    write("motion-velocity-comparison.json",output)
    np.savez_compressed(OUT/"motion-velocity-comparison.npz",**saved)
    for r in output: print(r["case"],r["mode"],r["first_second_arm_joint_rms_deg"],r["first_second_elbow_bend_mae_deg"],flush=True)


if __name__=="__main__":main()
