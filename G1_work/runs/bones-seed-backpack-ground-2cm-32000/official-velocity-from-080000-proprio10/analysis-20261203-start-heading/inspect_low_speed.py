"""核对4万轮低速手臂统计与名称初筛后的低速示范覆盖。"""
import json
import re
from pathlib import Path
import numpy as np

OUT=Path(__file__).resolve().parent
BASE=OUT.parent
PACK=BASE.parent/"official-velocity-distillation/packed"


def main():
    raw=np.load(OUT/"mixed40000-cruise.npz")
    measured=[]
    for speed in [.15,.30,.50,.75]:
        ids=np.flatnonzero((raw["goals"][:,0]==speed)&(raw["goals"][:,1:]==0).all(1))
        q=np.degrees(raw["state"][ids,250:,7:36].reshape(-1,29))
        measured.append(dict(speed=speed,measurement_time_s=[5,17],headings=[0,90,180,270],
            shoulder_roll_mean_deg=q[:,[16,23]].mean(0).tolist(),
            elbow_joint_mean_deg=q[:,[18,25]].mean(0).tolist(),
            wrist_roll_mean_deg=q[:,[19,26]].mean(0).tolist()))
    names=json.loads((PACK/"motion_names.json").read_text())
    arr={k:np.load(PACK/(k+".npy"),mmap_mode="r") for k in ("motion_ends","root_quat_w","root_lin_vel_w","root_ang_vel_w")}
    excluded=set(json.loads((BASE/"gait-comparison/gait-targets.json").read_text())["excluded_sources"])
    manifest=BASE.parent/"data/motions.jsonl"
    neutral=set()
    for line in manifest.read_text().splitlines():
        row=json.loads(line)
        if row["category"]=="Basic Locomotion Neutral":
            neutral.add(row["clip_id"])
    frames=[];clips=[]
    for i,(name,end) in enumerate(zip(names,arr["motion_ends"],strict=True)):
        source=name.rsplit("@",1)[0]
        original=re.sub(r"_M(?=\.csv$)","",source)
        if original in excluded or "_M.csv" in name:continue
        if not any(s in name for s in ("walk_forward","walk_ff_loop","neutral_walk","jog_forward_loop","run_forward_loop")):continue
        begin=int(arr["motion_ends"][i-1]) if i else 0
        points=list(range(begin+4,int(end)-77,5))
        frames.extend(points);clips.extend([i]*len(points))
    frames=np.array(frames);clips=np.array(clips)
    neutral_window=np.array([names[i].rsplit("@",1)[0] in neutral for i in clips])
    twists=[]
    for offset in [0,10,20,30,40,50]:
        ix=frames[:,None]+offset+np.arange(-4,5)
        w,x,y,z=np.moveaxis(arr["root_quat_w"][ix],-1,0)
        yaw=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
        v=arr["root_lin_vel_w"][ix]
        twists.append(np.stack([np.cos(yaw)*v[...,0]+np.sin(yaw)*v[...,1],
            -np.sin(yaw)*v[...,0]+np.cos(yaw)*v[...,1],arr["root_ang_vel_w"][ix,2]],axis=-1).mean(1))
    twist=np.stack(twists,axis=1)
    rows=[]
    for speed in [.15,.30,.50,.75]:
        tolerance=max(.05,.2*speed)
        pointwise=(abs(twist[:,:,0]-speed).max(1)<=tolerance)&(abs(twist[:,:,1]).max(1)<=.05)&(abs(twist[:,:,2]).max(1)<=.1)
        average=twist.mean(1)
        half_speed=np.stack([twist[:,:3,0].mean(1),twist[:,3:,0].mean(1)],axis=1)
        ok=(abs(average[:,0]-speed)<=tolerance)&(abs(average[:,1])<=.05)&(abs(average[:,2])<=.1)
        ok &= abs(half_speed-speed).max(1)<=max(.08,.25*speed)
        ids=np.flatnonzero(ok)
        ranked=ids[np.argsort(((twist[ids,:,0]-speed)**2).mean(1))]
        sources={names[clips[i]].rsplit("@",1)[0] for i in ids}
        examples=[]
        for i in ranked:
            source=names[clips[i]].rsplit("@",1)[0]
            if source in {r["source"] for r in examples}:continue
            examples.append(dict(source=source,packed_start=int(frames[i]),velocity_samples=twist[i].tolist()))
            if len(examples)==3:break
        neutral_ids=ids[neutral_window[ids]]
        neutral_sources={names[clips[i]].rsplit("@",1)[0] for i in neutral_ids}
        rows.append(dict(speed=speed,forward_tolerance=tolerance,pointwise_windows=int(pointwise.sum()),windows=len(ids),recordings=len(sources),
            neutral_category_windows=len(neutral_ids),neutral_category_recordings=len(neutral_sources),
            neutral_sources=sorted(neutral_sources),examples=examples))
    result=dict(measured=measured,demonstration_screen=dict(candidate_windows=len(frames),
        description="名称初筛；一秒内每0.2秒取9帧均值，再平均六个采样点；侧速均值绝对值<=0.05米/秒，转速均值绝对值<=0.1弧度/秒；前后半段速度各自接近目标；原留出集与镜像片段排除。逐点限制与中性步行类别分别计数；候选内容待逐段核对",coverage=rows))
    (OUT/"low-speed-review.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    for row in rows:print(row["speed"],row["windows"],row["recordings"],row["neutral_category_windows"],row["neutral_category_recordings"],flush=True)


if __name__=="__main__":main()
