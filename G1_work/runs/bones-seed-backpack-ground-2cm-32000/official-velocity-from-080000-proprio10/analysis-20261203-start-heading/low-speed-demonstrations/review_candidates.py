"""将低速参考按原时间轴重绘，计算速度、手臂与脚部几何量。"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from scan_library import OUT, WORK, yaw_of
sys.path.insert(0, str(OUT.parent))
from render_detail import View, gait, record
from summarize_detail import geometry
from data_tools.prepare_official_velocity import foot_clearance, control_windows
from data_tools.fs0_calibration import ReferenceGeometry


SELECTION = [
    (.15, "walk_forward_relax_impro_003__A001.csv"),
    (.15, "walk_randdir_relax_001__A005.csv"),
    (.15, "walk_forward_loop_001__A028.csv"),
    (.15, "walk_ff_loop_360_002__A053.csv"),
    (.15, "walking_random_direction_R_001__A431.csv"),
    (.15, "walk_180_R_001__A437.csv"),
    (.15, "walk_ff_start_180_R_very_slow_003__A443.csv"),
    (.15, "Stop_forward_Walk_001__A019.csv"),
    (.3, "walk_ff_start_180_R_slow_001__A443.csv"),
    (.3, "walk_ff_start_180_R_slow_001__A445.csv"),
    (.3, "walk_ff_stop_180_R_slow_001__A445.csv"),
    (.3, "walk_ff_start_180_R_very_slow_003__A444.csv"),
    (.3, "walking_random_direction_R_001__A428.csv"),
    (.3, "walking_random_direction_R_001__A431.csv"),
    (.3, "walk_forward_stop_002__A030.csv"),
    (.3, "Relaxed_walk_forward_002__A057.csv"),
    (.3, "walk_arc_cw_loop_R_slow_001__A444.csv"),
    (.5, "walk_ff_loop_180_R_slow_001__A443.csv"),
    (.5, "walk_ff_loop_180_R_slow_001__A444.csv"),
    (.5, "walk_ff_loop_180_R_slow_001__A445.csv"),
    (.5, "walk_ff_loop_180_R_slow_001__A446.csv"),
    (.5, "walk_ff_loop_180_R_very_slow_001__A444.csv"),
    (.5, "walk_ff_loop_180_R_very_slow_001__A446.csv"),
    (.75, "walk_forward_loop_001__A022.csv"),
    (.75, "walk_forward_loop_001__A024.csv"),
]


def slug(row):
    return f"{row['target_speed']:.2f}-"+Path(row["source"]).stem


def draw_frame(view, q, name, t, vx, phase):
    image=Image.new("RGB",(960,520),"#14242d")
    draw=ImageDraw.Draw(image)
    draw.text((12,5),name,font=record.font(17,True),fill="white")
    draw.text((12,31),f"示范时间 {t:.2f} 秒　前向实速 {vx:.3f} 米/秒　{phase}",font=record.font(18),fill="white")
    image.paste(view.frame(q,True),(0,85))
    image.paste(view.frame(q,False),(480,85))
    draw.text((12,90),"正面",font=record.font(17),fill="white")
    draw.text((492,90),"侧面",font=record.font(17),fill="white")
    return image


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--videos",nargs="*",default=[])
    args=parser.parse_args()
    source=json.loads((OUT/"library-scan.json").read_text())["candidates"]
    model,controller,_=gait.scene()
    view=View(model)
    reference_scene=ReferenceGeometry(WORK.parent/"g1_backpack_mjlab/xmls/g1.xml",json.loads((OUT.parent.parent.parent/"official-velocity-distillation/packed/joint_names.json").read_text()))
    details=[]
    try:
        for speed,name in SELECTION:
            row=dict(next(r for r in source if r["window_s"]==2 and r["target_speed"]==speed and Path(r["source"]).name==name))
            with np.load(WORK/row["path"]) as z:
                pos,quat,joints,linear=(z[x] for x in ("root_pos_w","root_quat_w","joint_pos","root_lin_vel_w"))
            first,last=row["longest_start_range"];last+=100
            q=np.concatenate((pos,quat,joints),axis=1)
            yaw=yaw_of(quat)
            vx=np.cos(yaw)*linear[:,0]+np.sin(yaw)*linear[:,1]
            vy=-np.sin(yaw)*linear[:,0]+np.cos(yaw)*linear[:,1]
            smoothed=np.convolve(np.pad(vx,(5,5),mode="edge"),np.ones(11)/11,mode="valid")
            arm,feet,_=geometry(model,q[first:last+1])
            clearance=foot_clearance(reference_scene,pos,quat,joints)
            contact=clearance < .04
            single=contact & ~contact[:,::-1]
            segment=slice(first,last+1)
            cycles=[]
            for side in (0,1):
                above=clearance[segment,side]>.025
                rising=np.flatnonzero(above & ~np.r_[False,above[:-1]])
                cycles.append(int(len(rising)))
            localfeet=feet-pos[segment,None,:]
            localx=np.cos(yaw[segment,None])*localfeet[:,:,0]+np.sin(yaw[segment,None])*localfeet[:,:,1]
            correlations=[]
            for side in (0,1):
                hand=arm[:,side*5+2]
                opposite=localx[:,1-side]
                correlations.append(float(np.corrcoef(hand,opposite)[0,1]))
            row.update(review_frame_range=[first,last],review_time_s=[first/50,last/50],
                reviewed_mean_forward=float(vx[segment].mean()),reviewed_mean_lateral=float(vy[segment].mean()),
                half_second_forward=[float(vx[i:min(i+25,last)].mean()) for i in range(first,last,25)],
                net_review_yaw_deg=float(np.degrees(yaw[last]-yaw[first])),
                elbow_bend_mean_deg=arm[:,[0,5]].mean(0).tolist(),elbow_bend_range_deg=np.percentile(arm[:,[0,5]],[5,95],axis=0).tolist(),
                shoulder_elevation_mean_deg=arm[:,[1,6]].mean(0).tolist(),
                wrist_roll_mean_deg=np.degrees(joints[segment][:,[19,26]]).mean(0).tolist(),
                wrist_x_range_m=np.ptp(arm[:,[2,7]],axis=0).tolist(),
                arm_opposite_leg_correlation=correlations,
                foot_clearance_range_m=np.stack([clearance[segment].min(0),clearance[segment].max(0)]).tolist(),
                foot_lift_events_over_2_5cm=cycles,
                full_clip_single_support_frames=single.sum(0).tolist(),
                segment_single_support_frames=single[segment].sum(0).tolist())
            valid=(clearance[::2].min(1)>-.05)&(pos[::2,2]>.49)
            flight=(clearance[::2]>.04).all(1)
            changes=np.flatnonzero(np.diff(flight,prepend=False,append=False))
            for a,b in zip(changes[::2],changes[1::2],strict=True):
                if b-a>=7:valid[a:b]=False
            row["recomputed_original_control_windows"]=list(control_windows(valid,clearance[::2],len(q)))
            points=np.linspace(first,last,8).astype(int)
            sheet=Image.new("RGB",(1920,520))
            for i,k in enumerate(points):
                frame=draw_frame(view,q[k],name,k/50,smoothed[k],"原始示范姿态")
                sheet.paste(frame.resize((480,260)),((i%4)*480,(i//4)*260))
            sheet.save(OUT/(slug(row)+".jpg"))
            if name in args.videos or "all" in args.videos:
                frames=range(max(0,first-25),min(len(q),last+26),2)
                proc=subprocess.Popen(["ffmpeg","-y","-loglevel","error","-f","rawvideo","-pix_fmt","rgb24",
                    "-s","960x520","-r","12.5","-i","-","-an","-c:v","libx264","-preset","veryfast","-crf","18",
                    "-threads","2","-pix_fmt","yuv420p",str(OUT/(slug(row)+".mp4"))],stdin=subprocess.PIPE)
                for k in frames:
                    label="半速 · 有效区间" if first<=k<=last else "半速 · 前后上下文"
                    proc.stdin.write(draw_frame(view,q[k],name,k/50,smoothed[k],label).tobytes())
                proc.stdin.close()
                assert proc.wait()==0
            details.append(row)
            print(name, "速度",round(row["reviewed_mean_forward"],3),"时间",row["review_time_s"],
                  "肘",np.round(row["elbow_bend_mean_deg"],1).tolist(),"单支撑",row["segment_single_support_frames"],flush=True)
    finally:
        view.renderer.close()
    (OUT/"reviewed-kinematics.json").write_text(json.dumps(details,ensure_ascii=False,indent=2)+"\n")


if __name__=="__main__":
    main()
