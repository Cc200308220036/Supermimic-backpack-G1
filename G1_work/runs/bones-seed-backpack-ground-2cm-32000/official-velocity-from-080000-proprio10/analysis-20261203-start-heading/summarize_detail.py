"""计算航向、侧移和手臂几何量，并输出可复查图表。"""
import json
import numpy as np
import mujoco
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from analyze_assets import OUT, EXPERIMENT, gait, heading, write


def geometry(model, qpos):
    d = mujoco.MjData(model)
    ids = {f"{side}_{part}": model.body(f"robot/{side}_{part}_link").id
           for side in ("left","right") for part in ("shoulder_roll","elbow","wrist_yaw","ankle_roll")}
    torso = model.body("robot/torso_link").id
    rows = []
    feet = []
    footyaw = []
    for q in qpos:
        d.qpos[:] = q
        mujoco.mj_fwdPosition(model,d)
        R = d.xmat[torso].reshape(3,3)
        row=[]
        for side in ("left","right"):
            shoulder,elbow,wrist = [d.xpos[ids[f"{side}_{part}"]] for part in ("shoulder_roll","elbow","wrist_yaw")]
            upper = elbow-shoulder
            fore = wrist-elbow
            bend = np.degrees(np.arccos(np.clip(upper@fore/np.linalg.norm(upper)/np.linalg.norm(fore),-1,1)))
            u = R.T@upper
            elevation=np.degrees(np.arccos(np.clip(-u[2]/np.linalg.norm(u),-1,1)))
            hand = R.T@(wrist-d.xpos[torso])
            row.extend([bend,elevation,*hand])
        rows.append(row)
        feet.append([d.xpos[ids[f"{side}_ankle_roll"]].copy() for side in ("left","right")])
        footyaw.append([np.arctan2(d.xmat[ids[f"{side}_ankle_roll"],3],d.xmat[ids[f"{side}_ankle_roll"],0]) for side in ("left","right")])
    return np.array(rows), np.array(feet), np.array(footyaw)


def main():
    font_manager.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    plt.rcParams["font.family"] = "Noto Sans CJK JP"
    plt.rcParams["axes.unicode_minus"] = False
    model, controller, _ = gait.scene()
    allrows=[]
    footrows=[]
    figure,axes=plt.subplots(2,2,figsize=(11,8))
    colors={"mixed40000":"#598d41","mixed50000":"#2988bd","heading10000":"#d66b32"}
    labels={"mixed40000":"上轮 4 万轮","mixed50000":"上轮 5 万轮","heading10000":"最新 1 万轮"}
    details={}
    for label,folder,key in [("mixed40000","navigation-mixed-50000/evaluation-20261203","step-040000"),
                             ("mixed50000","navigation-mixed-50000/evaluation-20261203","step-050000"),
                             ("heading10000","navigation-heading-10000/evaluation","step-010000")]:
        raw=np.load(OUT/f"{label}-cruise.npz")
        old=json.loads((EXPERIMENT/folder/"cruise.json").read_text())["results"][key]
        for n in range(len(raw["goals"])):
            goal=raw["goals"][n]
            if np.any(goal[1:]!=0) or goal[0]<=0: continue
            s=raw["state"][n]; v=raw["velocity"][n]
            yaw=np.unwrap(heading(s[:,3:7])); delta=yaw-yaw[0]
            initial=float(np.sin(delta[100])*v[100:,0].sum()*.02)
            turn=float((v[100:,0]*(np.sin(delta[101:])-np.sin(delta[100]))).sum()*.02)
            side=float((v[100:,1]*np.cos(delta[101:])).sum()*.02)
            cross=float((s[-1,:2]-s[100,:2])@[-np.sin(yaw[0]),np.cos(yaw[0])])
            course=np.arctan2(s[-100:,37].mean(),s[-100:,36].mean())
            body=np.angle(np.mean(np.exp(1j*yaw[-100:])))
            slip=np.arctan2(np.sin(course-body),np.cos(course-body))
            row=dict(model=label,goal=float(goal[0]),heading=int(raw["headings"][n]),
                yaw_precommand_deg=float(np.degrees(delta[50])),
                first_command_second_deg=float(np.degrees(delta[100]-delta[50])),
                initial_at_cruise_deg=float(np.degrees(delta[100])),
                cruise_yaw_deg=float(np.degrees(yaw[-1]-yaw[100])),
                final_course_relative_body_deg=float(np.degrees(slip)),
                final_cross_m=cross, original_final_cross_m=old[n]["final_cross_m"],
                mean_velocity=v[-600:].mean(0).tolist(), initial_heading_contribution_m=initial,
                subsequent_rotation_contribution_m=turn, lateral_contribution_m=side,
                integration_residual_m=cross-initial-turn-side)
            allrows.append(row)
            if goal[0]!=2: continue
            q=np.zeros((len(s),model.nq));q[:,:7]=s[:,:7];q[:,controller.qpos]=s[:,7:36]
            arm,foot,fyaw=geometry(model,q)
            down=raw["force"][n]>1
            for side_i,side_name in enumerate(("left","right")):
                events=[i for i in range(103,848) if down[i:i+3,side_i].all() and (~down[i-3:i,side_i]).all()]
                for i in events:
                    k=i+1
                    xy=foot[k,side_i,:2]-s[k,:2]
                    cy,sy=np.cos(yaw[k]),np.sin(yaw[k])
                    local=[cy*xy[0]+sy*xy[1],-sy*xy[0]+cy*xy[1]]
                    e=np.arctan2(np.sin(fyaw[k,side_i]-yaw[k]),np.cos(fyaw[k,side_i]-yaw[k]))
                    footrows.append(dict(model=label,heading=int(raw["headings"][n]),side=side_name,time_s=k*.02,
                        local_x=float(local[0]),local_y=float(local[1]),foot_yaw_relative_deg=float(np.degrees(e)),
                        world_xy=foot[k,side_i,:2].tolist()))
            if raw["headings"][n]==0:
                t=np.arange(851)*.02
                c=colors[label]
                pos=s[:,:2]-s[0,:2]
                forward=pos@np.array([np.cos(yaw[0]),np.sin(yaw[0])])
                lateral=pos@np.array([-np.sin(yaw[0]),np.cos(yaw[0])])
                axes[0,0].plot(forward,lateral,label=labels[label],color=c)
                axes[0,1].plot(t,np.degrees(delta),color=c,label=labels[label])
                for a in [axes[1,0],axes[1,1]]: a.axvline(2,color="gray",ls=":")
                vv=v[:850].reshape(17,50,3).mean(1)
                axes[1,0].plot(np.arange(17)+.5,vv[:,0],color=c,label=labels[label])
                axes[1,1].plot(np.arange(17)+.5,vv[:,1],color=c,label=labels[label])
                details[label]=dict(left_elbow_bend_deg_mean=float(arm[100:,0].mean()),right_elbow_bend_deg_mean=float(arm[100:,5].mean()))
    write("cruise-decomposition.json",allrows)
    write("foot-landings.json",footrows)
    write("cruise-arm-geometry.json",details)
    for a in axes.ravel(): a.grid(alpha=.25);a.legend(fontsize=8)
    axes[0,0].set(xlabel="沿试验初始朝向的位移（米）",ylabel="侧向位移（米）",title="2.0 米/秒，起始朝向组 0°，补充回放")
    axes[0,1].set(xlabel="仿真时间（秒）",ylabel="机体航向相对初始值（度）")
    axes[1,0].set(xlabel="仿真时间（秒）",ylabel="机体前向实速（米/秒）")
    axes[1,1].set(xlabel="仿真时间（秒）",ylabel="机体侧向实速（米/秒）")
    figure.tight_layout();figure.savefig(OUT/"straight-motion.png",dpi=150);plt.close(figure)
    raw=np.load(OUT/"latest-native-detail.npz")
    arm,feet,_=geometry(model,raw["qpos"])
    np.savez_compressed(OUT/"native-geometry.npz",arm=arm,feet=feet)
    samples=[]
    for t in [0,.1,.2,1,1.5,1.7,2,2.5,5.5,5.6,5.7,6,6.5,14.5,14.7,15,15.5]:
        k=round(t*50)
        samples.append(dict(time=t, geometry=arm[k].tolist(),
            arm_joint_degrees=np.degrees(raw["qpos"][k,controller.qpos[15:]]).tolist(),
            target_arm_degrees=np.degrees(raw["target"][min(k,len(raw["target"])-1),15:]).tolist(),
            velocity_02s=raw["velocity"][max(0,k-10):max(1,k)].mean(0).tolist()))
    demo=np.load(OUT/"matched-demonstrations.npz")
    reference=[]
    for k in demo.files:
        if k.endswith("_qpos"):
            r,_,_=geometry(model,demo[k]);reference.append(dict(name=k,geometry_time_0_02_05_1=r[[0,10,25,50]].tolist()))
    write("arm-detail.json",dict(geometry_columns=[f"{s}_{v}" for s in ("left","right") for v in ("bend_deg","upper_arm_elevation_deg","wrist_x","wrist_y","wrist_z")],
        joint_names=controller.layout["joint_names"][15:],samples=samples,references=reference))
    print("指标与图表完成",flush=True)


if __name__=="__main__":
    main()
