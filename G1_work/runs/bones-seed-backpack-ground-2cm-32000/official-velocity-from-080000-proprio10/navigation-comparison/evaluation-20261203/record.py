"""从本次逐控制步的原生仿真姿态制作同步录像。"""
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from evaluate_gait import GROUPS, OUT, PHASES, rotation, scene

FONT = Path("/usr/share/fonts/opentype/noto")
WHITE = "#f1f5f2"
MUTED = "#c2cbd3"
INK = "#162530"
COLORS = ("#7ccae8", "#ffb475", "#9ed0aa")
NAMES = ("对照组", "实验组")
W, H = 1280, 556


def font(size, bold=False):
    family = "Bold" if bold else "Regular"
    return ImageFont.truetype(str(FONT / f"NotoSansCJK-{family}.ttc"), size, index=2)


TITLE, LABEL, STAT, NOTE = font(27, True), font(22, True), font(18), font(15)


@contextmanager
def video(name):
    path=OUT / name
    pending=path.with_suffix(".partial.mp4")
    process=subprocess.Popen(["ffmpeg","-y","-loglevel","error","-f","rawvideo","-pix_fmt","rgb24",
        "-s",f"{W}x{H}","-r","25","-i","-","-an","-c:v","libx264","-preset","veryfast",
        "-threads","3","-crf","18","-pix_fmt","yuv420p","-movflags","+faststart",str(pending)],stdin=subprocess.PIPE)
    try:
        yield lambda f: process.stdin.write(f.tobytes())
    finally:
        process.stdin.close()
        status=process.wait()
    if status:
        raise RuntimeError("视频编码出错")
    pending.replace(path)


class View:
    def __init__(self, model, width):
        self.model=model
        self.data=mujoco.MjData(model)
        self.opt=mujoco.MjvOption()
        self.opt.sitegroup[:]=0
        self.opt.geomgroup[3:]=0
        self.renderer=mujoco.Renderer(model,height=370,width=width)
        self.cam=mujoco.MjvCamera()

    def frame(self, pose, start, paired=False):
        self.data.qpos[:]=pose
        mujoco.mj_forward(self.model,self.data)
        self.cam.lookat[:]=[pose[0],pose[1],.68]
        direction=rotation(start[3:7])[:2,0]
        self.cam.azimuth=np.degrees(np.arctan2(direction[1],direction[0]))+(93 if paired else 106)
        self.cam.distance=2.42 if paired else 2.50
        self.cam.elevation=-6 if paired else -8
        self.renderer.update_scene(self.data,camera=self.cam,scene_option=self.opt)
        return Image.fromarray(self.renderer.render())


def base(title, subtitle):
    img=Image.new("RGB",(W,H),INK)
    draw=ImageDraw.Draw(img)
    draw.text((22,7),title,font=TITLE,fill=WHITE)
    draw.text((W-22,18),subtitle,font=STAT,fill=MUTED,anchor="rt")
    draw.line((20,54,W-20,54),fill="#425564")
    return img


def navigation(model, raw):
    series=[(raw[g+"_qpos"],raw[g+"_velocity"],raw[g+"_force"]) for g in GROUPS]
    goal,phase=raw["goal"],raw["phase"]
    steps=min(len(goal),*(len(s[1]) for s in series))
    shell=base("背包 G1　连续变速、转弯与停车","原生 MuJoCo　 ·　同步原速")
    view=View(model,640)
    try:
        with video("导航走停对比.mp4") as write:
            for i in range(1,steps+1,2):
                img=shell.copy()
                dr=ImageDraw.Draw(img)
                for j,(q,v,forces) in enumerate(series):
                    x=j*640
                    img.paste(view.frame(q[i],q[0]),(x,112))
                    dr.text((x+20,66),NAMES[j],font=LABEL,fill=COLORS[j])
                    actual=v[max(0,i-10):i].mean(axis=0)
                    dr.text((x+126,69),f"前进 {actual[0]:.2f} m/s      转向 {actual[2]:+.2f} rad/s",font=STAT,fill=WHITE)
                    stance=forces[i-1]>1
                    contact=["腾空","左脚着地","右脚着地","双脚着地"][int(stance[0])+2*int(stance[1])]
                    dr.text((x+618,70),contact,font=STAT,fill=COLORS[j],anchor="rt")
                dr.line((640,57,640,480),fill="#677885")
                k=phase[i-1]
                dr.text((22,491),PHASES[k][0],font=LABEL,fill=WHITE)
                dr.text((204,494),f"指令　前进 {goal[i-1,0]:.2f} m/s     转向 {goal[i-1,2]:+.2f} rad/s",font=STAT,fill=MUTED)
                dr.text((W-24,495),f"{i*.02:.1f} / {len(goal)*.02:.1f} 秒",font=STAT,fill=WHITE,anchor="rt")
                dr.rectangle((22,537,W-22,541),fill="#465968")
                dr.rectangle((22,537,22+(W-44)*i/len(goal),541),fill="#ccd8df")
                write(img)
    finally:
        view.renderer.close()


def examples(model, raw, gait):
    names=("重定向动作示范",*NAMES)
    colors=(COLORS[2],*COLORS[:2])
    shell=base("同一段行走示范下的膝髋动作","固定侧视　 ·　半速回放")
    view=View(model,424)
    try:
        with video("示范与两组步态慢放.mp4") as write:
            for case in range(3):
                item=gait["paired"][case]
                q=[raw[f"clip{case}_{key}"] for key in ("reference",*GROUPS)]
                assert all(len(part)==100 for part in q)
                for start in q[1:]:
                    np.testing.assert_allclose(start[0],q[0][0],atol=1e-7)
                for i in range(100):
                    img=shell.copy()
                    dr=ImageDraw.Draw(img)
                    for j,poses in enumerate(q):
                        x=2+j*426
                        dr.text((x+16,67),names[j],font=LABEL,fill=colors[j])
                        knee = [int(model.joint("robot/"+s+"_knee_joint").qposadr[0]) for s in ("left","right")]
                        angles=np.rad2deg(poses[i,knee])
                        dr.text((x+406,74),f"左膝 {angles[0]:.0f}°   右膝 {angles[1]:.0f}°",font=STAT,fill=WHITE,anchor="rt")
                        img.paste(view.frame(poses[i],poses[0],True),(x,112))
                    dr.text((20,491),f"片段 {case+1} / 3",font=LABEL,fill=WHITE)
                    dr.text((197,493),f"平均前进指令 {item['command_mean'][0]:.2f} m/s　　同一起始姿态和速度",font=STAT,fill=MUTED)
                    dr.text((W-20,495),f"动作时间 {i*.02:.2f} 秒",font=STAT,fill=WHITE,anchor="rt")
                    dr.text((20,529),Path(item["source"]).stem,font=NOTE,fill=MUTED)
                    write(img)
    finally:
        view.renderer.close()


if __name__=="__main__":
    model,_,_=scene()
    with np.load(OUT/"replay.npz") as raw:
        navigation(model,raw)
        examples(model,raw,json.loads((OUT/"gait.json").read_text()))
