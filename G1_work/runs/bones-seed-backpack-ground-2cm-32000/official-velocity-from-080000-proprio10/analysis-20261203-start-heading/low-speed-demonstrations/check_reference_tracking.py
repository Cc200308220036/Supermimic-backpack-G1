"""用4万轮动作分支做三段两秒慢走跟踪，检验参考姿态的短时可执行性。"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import mujoco

from scan_library import OUT, WORK, yaw_of
sys.path.insert(0,str(OUT.parent))
from analyze_assets import gait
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
    checkpoint=weights()["mixed40000"]
    cfg=load_runner_cfg({"runner_cfg":json.loads((checkpoint/"metadata.json").read_text())["runner"]})
    wm=SimpleNamespace(representation=GenCoordRepresentation(model.nu,torch.tensor(c.offset)),
                       num_actions=model.nu,num_goals=c.layout["env_goal_dim"])
    actor=build_actor(cfg,wm,"cpu").eval()
    actor.load_state_dict(torch.load(checkpoint/"actor.pt",map_location="cpu",weights_only=True),strict=True)
    actor.set_slot_mix({"motion":1.0})
    rows=json.loads((OUT/"reviewed-kinematics.json").read_text())
    output=[];saved={}
    for name,start in [("walk_ff_start_180_R_slow_001__A445.csv",125),
                       ("walk_ff_start_180_R_slow_001__A443.csv",250),
                       ("walk_ff_loop_180_R_slow_001__A444.csv",50)]:
        row=next(r for r in rows if Path(r["source"]).name==name)
        with np.load(WORK/row["path"]) as z:
            arr={k:z[k] for k in ("root_pos_w","root_quat_w","root_lin_vel_w","root_ang_vel_w","joint_pos","joint_vel")}
        d=gait.load_start(model,c,arr,start,True)
        history=np.tile(c.sensor(d,gait.rotation(d.qpos[3:7]),np.zeros(29)),(10,1))
        poses=[d.qpos.copy()];velocities=[];tilts=[]
        tensor=lambda v:torch.tensor(v,dtype=torch.float32)
        torso=model.body("robot/torso_link").id
        for i in range(100):
            f=start+i;idx=f+np.arange(10)*5
            assert idx[-1]<len(arr["joint_pos"])
            content=np.concatenate([arr["joint_pos"][idx],arr["joint_vel"][idx]],axis=-1).reshape(1,-1)
            _,goal=_assemble_goal(tensor(content),tensor(d.qpos[None,:3]),tensor(d.qpos[None,3:7]),
                                 tensor(arr["root_pos_w"][idx][None]),tensor(arr["root_quat_w"][idx][None]))
            action=actor(build_actor_obs_td({"motion":goal},tensor(history[None]))).numpy()[0]
            d.ctrl[c.ctrl]=c.offset+c.scale*action
            mujoco.mj_step(model,d,nstep=4);mujoco.mj_forward(model,d)
            history[:-1]=history[1:];history[-1]=c.sensor(d,gait.rotation(d.qpos[3:7]),action)
            rot=gait.rotation(d.qpos[3:7]);heading=rot[:2,0]/np.linalg.norm(rot[:2,0])
            velocities.append(float(heading@d.qvel[:2]));poses.append(d.qpos.copy())
            tilts.append(float(np.degrees(np.arccos(np.clip(d.xmat[torso,8],-1,1)))))
        q=np.asarray(poses)
        ref=np.concatenate((arr["root_pos_w"][start:start+101],arr["root_quat_w"][start:start+101],arr["joint_pos"][start:start+101]),axis=1)
        arm_actual,_,_=geometry(model,q)
        arm_reference,_,_=geometry(model,ref)
        error=np.degrees(q[1:,c.qpos[15:]]-ref[1:,c.qpos[15:]])
        yaw=yaw_of(arr["root_quat_w"][start:start+100]);linear=arr["root_lin_vel_w"][start:start+100]
        target=np.cos(yaw)*linear[:,0]+np.sin(yaw)*linear[:,1]
        result=dict(source=row["source"],source_frame_range=[start,start+100],duration_s=2,
                    arm_joint_rms_deg=float(np.sqrt(np.mean(error**2))),
                    elbow_bend_mae_deg=float(abs(arm_actual[1:,[0,5]]-arm_reference[1:,[0,5]]).mean()),
                    actual_mean_vx=float(np.mean(velocities)),reference_mean_vx=float(target.mean()),
                    min_root_height=float(q[:,2].min()),max_torso_tilt_deg=max(tilts),
                    fell=bool(q[:,2].min()<.48 or max(tilts)>45 or not np.isfinite(q).all()))
        output.append(result);saved[name+"_actual"]=q;saved[name+"_reference"]=ref
        print(name,result,flush=True)
    (OUT/"reference-tracking.json").write_text(json.dumps(dict(checkpoint=str(checkpoint),input="完整动作示范及十帧本体",cases=output),ensure_ascii=False,indent=2)+"\n")
    np.savez_compressed(OUT/"reference-tracking.npz",**saved)


if __name__=="__main__":main()
