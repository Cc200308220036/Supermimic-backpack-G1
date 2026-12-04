"""整理经画面核对的片段范围，保留原始录制和现有动作包定位。"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

from scan_library import OUT, WORK, yaw_of
sys.path.insert(0,str(OUT.parent))
from analyze_assets import gait
from data_tools.prepare_official_velocity import foot_clearance
from data_tools.fs0_calibration import ReferenceGeometry


NOTES = {
    "walk_forward_relax_impro_003__A001.csv": ("排除", "抱臂后双臂明显外展和平举，包含手势"),
    "walk_randdir_relax_001__A005.csv": ("起步参考", "先近静止，末端明显加速，双手自由"),
    "walk_forward_loop_001__A028.csv": ("制动留出参考", "持续减速至站立；保留原留出用途"),
    "walk_ff_loop_360_002__A053.csv": ("制动参考", "前向速度由约0.3降至近零"),
    "walking_random_direction_R_001__A431.csv": ("低速转向补充", "双手自由；包含转向，使用实际三维速度曲线"),
    "walk_180_R_001__A437.csv": ("起停过渡参考", "中间近停，随后再次迈步"),
    "walk_ff_start_180_R_very_slow_003__A443.csv": ("制动参考", "末端减速至近静止，双手自由"),
    "Stop_forward_Walk_001__A019.csv": ("起停过渡参考", "小幅调整后末端明显加速"),
    "walk_ff_start_180_R_slow_001__A443.csv": ("持续慢走", "约0.35米/秒，低抬脚，双手自由小幅摆动"),
    "walk_ff_start_180_R_slow_001__A445.csv": ("持续慢走", "约0.30米/秒，肩部幅度适中，双肘自然弯曲，手掌随腕部小幅变化"),
    "walk_ff_stop_180_R_slow_001__A445.csv": ("慢走及制动", "中段自然慢走，末端制动；按时间分开使用"),
    "walk_ff_start_180_R_very_slow_003__A444.csv": ("短慢走及制动", "前段小步慢走，后段减速；使用核对后的短段"),
    "walking_random_direction_R_001__A428.csv": ("短慢走", "小步自然行走，摆臂幅度小"),
    "walk_forward_stop_002__A030.csv": ("排除", "两前臂持续外转、手掌朝上，腕部转角幅度大"),
    "Relaxed_walk_forward_002__A057.csv": ("制动补充", "手臂自由，末端减速且伴随航向变化"),
    "walk_arc_cw_loop_R_slow_001__A444.csv": ("低速转向补充", "自然弧线慢走，使用实际转向指令"),
}

# Frame ranges are source-relative and end-exclusive; retain real speed labels.
RANGES = [
    ("walk_ff_start_180_R_slow_001__A445.csv",125,425,"持续慢走","优先"),
    ("walk_ff_start_180_R_slow_001__A443.csv",250,450,"持续慢走","补充"),
    ("walk_ff_stop_180_R_slow_001__A445.csv",100,250,"持续慢走","优先"),
    ("walk_ff_stop_180_R_slow_001__A445.csv",250,324,"制动","补充"),
    ("walk_ff_start_180_R_very_slow_003__A444.csv",4,104,"短慢走","补充"),
    ("walking_random_direction_R_001__A428.csv",100,215,"短慢走","补充"),
    ("walking_random_direction_R_001__A431.csv",204,304,"低速转向","补充"),
    ("walking_random_direction_R_001__A431.csv",1039,1139,"低速转向","补充"),
    ("walk_arc_cw_loop_R_slow_001__A444.csv",449,569,"低速转向","补充"),
    ("walk_ff_loop_180_R_slow_001__A443.csv",64,209,"持续慢走","优先"),
    ("walk_ff_loop_180_R_slow_001__A444.csv",4,374,"持续慢走","优先"),
    ("walk_ff_loop_180_R_slow_001__A445.csv",54,254,"持续慢走","优先"),
    ("walk_ff_loop_180_R_slow_001__A446.csv",4,394,"持续慢走","优先"),
    ("walk_ff_loop_180_R_very_slow_001__A444.csv",119,464,"持续慢走","优先"),
    ("walk_ff_loop_180_R_very_slow_001__A446.csv",4,464,"持续慢走","优先"),
    ("walk_forward_loop_001__A022.csv",244,384,"行走留出","原留出"),
    ("walk_forward_loop_001__A024.csv",59,274,"行走变速留出","原留出"),
    ("walk_forward_loop_001__A028.csv",669,769,"制动留出","原留出"),
]


def main():
    rows=json.loads((OUT/"reviewed-kinematics.json").read_text())
    review=[]
    for row in rows:
        name=Path(row["source"]).name
        decision,note=NOTES.get(name,("自然循环行走", "手臂自然下垂并随步态小幅摆动；双手自由"))
        review.append(dict(source=row["source"],target_speed=row["target_speed"],
                           review_time_s=row["review_time_s"],decision=decision,note=note,
                           sheet=f"{row['target_speed']:.2f}-{Path(name).stem}.jpg"))
    (OUT/"visual-review.json").write_text(json.dumps(review,ensure_ascii=False,indent=2)+"\n")
    curated=[]
    for name,start,end,phase,priority in RANGES:
        row=next(r for r in rows if Path(r["source"]).name==name)
        with np.load(WORK/row["path"]) as z:
            yaw=yaw_of(z["root_quat_w"]);lin=z["root_lin_vel_w"];ang=z["root_ang_vel_w"]
            joints=z["joint_pos"];pos=z["root_pos_w"]
        seg=slice(start,end)
        vx=np.cos(yaw)*lin[:,0]+np.sin(yaw)*lin[:,1]
        vy=-np.sin(yaw)*lin[:,0]+np.cos(yaw)*lin[:,1]
        available=[]
        for r in row["packed_ranges"]:
            starts=np.arange(r["source_start"]+4,r["source_end"]-77,5)
            starts=starts[(starts>=start)&(starts+77<end)]
            if len(starts):
                frames=r["packed_start"]+starts-r["source_start"]
                available.append(dict(source_start_frames=starts.tolist(),packed_start_frames=frames.tolist()))
        curated.append(dict(source=row["source"],path=row["path"],fps=50,source_frame_range=[start,end],
            source_time_s=[start/50,end/50],duration_s=(end-start)/50,phase=phase,priority=priority,
            holdout=row["holdout"],mean_velocity=[float(vx[seg].mean()),float(vy[seg].mean()),float(ang[seg,2].mean())],
            half_second_forward=[float(vx[i:min(i+25,end)].mean()) for i in range(start,end,25)],
            net_yaw_deg=float(np.degrees(yaw[end-1]-yaw[start])),
            wrist_roll_mean_deg=np.degrees(joints[seg][:,[19,26]]).mean(0).tolist(),
            mean_root_height=float(pos[seg,2].mean()),packed_usable_starts=available,
            data_action="保留原留出用途" if row["holdout"] else (
                "阶段标注；区间短于当前展开及未来目标长度" if end-start<=77 else (
                    "现有动作包内可选择" if available else "源区间需加入速度动作包"))))
    result=dict(status="已核对示范内容及范围；训练素材选择清单",frame_convention="源帧0起算、末端不含，50赫兹；窗口77帧余量覆盖32步展开与45帧未来目标",
                reviewed_source_count=len({r["source"] for r in rows}),reviewed_windows=len(rows),entries=curated)
    (OUT/"reviewed-references.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    names=json.loads((OUT.parent.parent.parent/"official-velocity-distillation/packed/joint_names.json").read_text())
    scene=ReferenceGeometry(WORK.parent/"g1_backpack_mjlab/xmls/g1.xml",names)
    diagnostic=[]
    for name in ["walk_ff_start_180_R_slow_001__A443.csv","walk_ff_start_180_R_slow_001__A445.csv"]:
        row=next(r for r in rows if Path(r["source"]).name==name)
        with np.load(WORK/row["path"]) as z:
            feet=foot_clearance(scene,z["root_pos_w"],z["root_quat_w"],z["joint_pos"])
            height=z["root_pos_w"][:,2]
        counts={}
        for value in [.04,.025]:
            contact=feet[::2]<value
            single=contact & ~contact[:,::-1]
            counts[str(value)]=single.sum(0).tolist()
        diagnostic.append(dict(source=row["source"],foot_peak_m=feet.max(0).tolist(),
            foot_min_m=feet.min(0).tolist(),min_root_height=float(height.min()),
            single_support_counts_at_25hz=counts,original_control_windows=row["recomputed_original_control_windows"]))
    (OUT/"selection-diagnostic.json").write_text(json.dumps(diagnostic,ensure_ascii=False,indent=2)+"\n")
    font_manager.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    plt.rcParams.update({"font.family":"Noto Sans CJK JP","axes.unicode_minus":False})
    fig,axes=plt.subplots(3,1,figsize=(10,8),layout="constrained")
    examples=[("walk_forward_loop_001__A028.csv",600,800,"约0.15米/秒候选：处于制动阶段"),
              ("walk_ff_start_180_R_slow_001__A445.csv",0,450,"自然持续慢走：源区间2.5～8.5秒"),
              ("walk_ff_loop_180_R_slow_001__A444.csv",0,400,"自然循环慢走：平均约0.49米/秒")]
    for ax,(name,first,last,title) in zip(axes,examples,strict=True):
        row=next(r for r in rows if Path(r["source"]).name==name)
        with np.load(WORK/row["path"]) as z:
            yaw=yaw_of(z["root_quat_w"]);v=z["root_lin_vel_w"]
            vx=np.cos(yaw)*v[:,0]+np.sin(yaw)*v[:,1]
        smooth=np.convolve(np.pad(vx,(5,5),mode="edge"),np.ones(11)/11,mode="valid")
        ax.plot(np.arange(first,last)/50,smooth[first:last],lw=1.6,label="0.22秒局部平均实速")
        ax.set(title=title,ylabel="前向速度（米/秒）",xlabel="原始示范时间（秒）")
        ax.grid(alpha=.2);ax.set_ylim(-.05,.8)
        if "A445" in name:ax.axvspan(2.5,8.5,color="#83ba8d",alpha=.2,label="选取的持续慢走范围")
        ax.legend(loc="upper right")
    fig.savefig(OUT/"speed-phases.png",dpi=150)
    plt.close(fig)
    for row in curated:
        print(Path(row["source"]).name,row["source_time_s"],row["phase"],np.round(row["mean_velocity"],3).tolist(),row["data_action"])
    print("筛选诊断",json.dumps(diagnostic,ensure_ascii=False))


if __name__=="__main__":main()
