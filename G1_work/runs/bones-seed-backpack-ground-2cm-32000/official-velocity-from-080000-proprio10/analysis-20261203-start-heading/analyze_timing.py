"""测量腕部与对侧脚踝前后摆动的相关性。"""
import numpy as np
from analyze_assets import OUT, EXPERIMENT, gait, heading, write
from summarize_detail import geometry


def correlations(q, arm, foot, lo, hi):
    yaw=heading(q[:,3:7])
    delta=foot[:,:,:2]-q[:,None,:2]
    fore=delta[:,:,0]*np.cos(yaw)[:,None]+delta[:,:,1]*np.sin(yaw)[:,None]
    return [float(np.corrcoef(arm[lo:hi,2+5*j],fore[lo:hi,1-j])[0,1]) for j in range(2)]


def main():
    model,_,_=gait.scene()
    raw=np.load(OUT/"latest-native-detail.npz")
    geo=np.load(OUT/"native-geometry.npz")
    paired=np.load(EXPERIMENT/"navigation-heading-10000/evaluation/step-010000-replay.npz")
    rows=[]
    for lo,hi in [(1.5,2.5),(5.5,6.5),(6.5,10.5),(11.5,14.5),(15.5,19.5)]:
        rows.append(dict(case="latest",time_s=[lo,hi],opposite_hand_foot_correlation=
            correlations(raw["qpos"],geo["arm"],geo["feet"],round(lo*50),round(hi*50))))
    for i in range(3):
        for name in ["reference","clip"]:
            q=paired[f"{name}{i}"]
            arm,foot,_=geometry(model,q)
            rows.append(dict(case=f"{name}{i}",time_s=[0,2],opposite_hand_foot_correlation=correlations(q,arm,foot,0,100)))
    write("arm-leg-timing.json",rows)
    print("摆臂时序分析完成",flush=True)


if __name__=="__main__":main()
