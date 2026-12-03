"""从同一次原生仿真轨迹制作同步走停录像和速度、路径图。"""
from pathlib import Path
import json
import subprocess
import sys

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from run_comparison import OUT, DT, GROUPS, PHASES, scene
from deploy.run_motion import rotation

FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
W, H = 1280, 662
COLORS = ("#12809d", "#b96023")
LIGHT = ("#65d3ed", "#ffac71")
NAMES = ("步态对照组", "步态姿态组")
DARK = "#132332"


def font(size, bold=False):
    return ImageFont.truetype(BOLD if bold else FONT, size, index=2)


def read_trace(group):
    trace = np.genfromtxt(OUT / f"{group}.csv", delimiter=",", names=True)
    poses = np.load(OUT / f"{group}-poses.npz")["qpos"]
    assert len(trace) == 1900 and len(poses) == 1901
    yaw0 = np.arctan2(*rotation(poses[0,3:7])[[1,0],0])
    a, b = np.cos(yaw0), np.sin(yaw0)
    xy = (poses[:,:2] - poses[0,:2]) @ np.array([[a,-b],[b,a]])
    angle = np.degrees(np.unwrap(np.r_[yaw0, trace["yaw_rad"]]) - yaw0)
    velocity = np.r_[0., trace["forward_m_s"]]
    cs = np.r_[0.,np.cumsum(velocity)]
    right = np.arange(len(velocity)) + 1
    left = np.maximum(0, right - 10)
    smooth = (cs[right] - cs[left]) / (right - left)
    return trace, poses, xy, angle, smooth


def summary_plot(data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties, fontManager
    fontManager.addfont(FONT)
    plt.rcParams.update({"font.family": FontProperties(fname=FONT).get_name(), "axes.unicode_minus": False})
    fig, axes = plt.subplots(2,1, figsize=(11,7), gridspec_kw={"height_ratios":[1,1.15]}, layout="constrained")
    speed, route = axes
    times = np.arange(1901)*DT
    speed.step(times, np.r_[0.,data[0][0]["target_m_s"]], where="pre", color="#56616d",
               ls="--",lw=1.4,label="速度指令")
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(alpha=.19)
    for i, (_, _, xy, angle, smooth) in enumerate(data):
        speed.plot(times, smooth, c=COLORS[i],label=NAMES[i],lw=1.8)
        route.plot(*xy.T, c=COLORS[i], lw=2, label=NAMES[i])
        route.plot(*xy[-1], "o", color=COLORS[i])
        route.annotate(f"{NAMES[i]}  {xy[-1,1]:+.2f} m",xy[-1],xytext=(-7,8),textcoords="offset points",
                       ha="right",color=COLORS[i],fontsize=9)
    speed.set(xlim=(0,38), ylim=(-.15, .91), ylabel="前进速度（m/s）", xlabel="仿真时间（秒）",
              title="四档走停  |  机体前进速度（0.2 秒移动平均）")
    speed.legend(ncol=3, loc="upper left",frameon=False)
    route.set_aspect("equal", adjustable="box")
    route.axhline(0,ls="--",lw=1,color="#697680")
    route.set(xlim=(-.3,9),ylim=(-3.15,1.15),xlabel="沿起始朝向（米）",ylabel="向左偏移（米）",
              title="同一起点的地面轨迹  |  两轴等比例")
    route.scatter(0,0,c="#203142",s=25,zorder=5)
    fig.savefig(OUT / "speed-and-path.png", dpi=165)
    plt.close(fig)


def movie(data):
    model, _, _ = scene()
    state = mujoco.MjData(model)
    view = mujoco.MjvOption()
    view.sitegroup[:] = 0
    view.geomgroup[3:] = 0
    cam = mujoco.MjvCamera()
    start = rotation(data[0][1][0,3:7])[:,0]
    cam.azimuth = np.degrees(np.arctan2(start[1],start[0])) + 126
    cam.elevation, cam.distance = -9, 2.58
    title, section, body, small = font(28,True),font(22,True),font(19),font(15)
    base = Image.new("RGB",(W,H),DARK)
    dr = ImageDraw.Draw(base)
    dr.text((20,9),"背包 G1  |  四档速度与停车",font=title,fill="white")
    dr.rectangle((0,53,W,108),fill="#213445")
    for j, name in enumerate(NAMES):
        x=j*640
        dr.rectangle((x+18,69,x+22,95),fill=LIGHT[j])
        dr.text((x+33,67),name,font=section,fill=LIGHT[j])
    dr.line((639,53,639,461),fill="#9badb8")
    dr.text((20,472),"机体前进速度    m/s",font=body,fill="white")
    dr.text((923,472),"俯视轨迹    沿起始朝向向右，双轴等比例",font=small,fill="white")
    sx=lambda t: 51 + t/38*816
    sy=lambda v: 615 - v*107
    for val in (0,.3,.6,.9):
        yy=sy(val)
        dr.line((49,yy,870,yy),fill="#344858")
        dr.text((13,yy-11),str(val),font=small,fill="#a9bdca")
    for sec in (0,5,10,15,20,25,30,35,38):
        dr.text((sx(sec)-6,631),str(sec),font=small,fill="#b9c6d0")
    dr.text((882,631),"秒",font=small,fill="#b9c6d0")
    dr.text((259,473),"虚线  指令",font=small,fill="#d4dce2")
    dr.text((389,473),"对照组",font=small,fill=LIGHT[0])
    dr.text((482,473),"姿态组",font=small,fill=LIGHT[1])
    dr.text((585,473),"曲线为最近 0.2 秒均值",font=small,fill="#b9c6d0")
    px=lambda x: 931+36*x
    py=lambda y: 535-36*y
    dr.line((px(0),py(0),px(9),py(0)),fill="#798c99")
    for dist in (0,4,8):
        dr.line((px(dist),py(0)-3,px(dist),py(0)+3),fill="#91a4b2")
        dr.text((px(dist)-6,py(.91)-7),f"{dist} m",font=small,fill="#b8c6ce")
    xprev=0
    vprev=0
    for _, target, steps in PHASES:
        xnext=xprev+steps*DT
        dr.line((sx(xprev),sy(vprev),sx(xprev),sy(target)),fill="#b8c4cd",width=1)
        for start_px in range(int(sx(xprev)),int(sx(xnext)),10):
            dr.line((start_px,sy(target),min(start_px+5,sx(xnext)),sy(target)),fill="#d9e1e5",width=2)
        xprev,vprev=xnext,target
    curves = [[(sx(i*DT),sy(smooth[i])) for i in range(0,1901,2)] for *_,smooth in data]
    routes = [[(px(x),py(y)) for x,y in dataset[2][::2]] for dataset in data]
    path=OUT/"four-speed-comparison.mp4"
    pending=OUT/"four-speed-comparison.partial.mp4"
    proc=subprocess.Popen(["ffmpeg","-y","-loglevel","error","-f","rawvideo","-pix_fmt","rgb24",
                            "-s",f"{W}x{H}","-r","25","-i","-","-an","-c:v","libx264","-preset","veryfast",
                            "-threads","3","-crf","19","-pix_fmt","yuv420p","-movflags","+faststart",str(pending)],
                          stdin=subprocess.PIPE)
    with mujoco.Renderer(model, height=352,width=640) as renderer:
        try:
            for frame in range(1,951):
                i=frame*2
                phase=int(data[0][0]["phase"][i-1])
                target=PHASES[phase][1]
                segment=("起始站立" if phase==0 else f"第{(phase+1)//2}档" + ("行走" if phase%2 else "停车"))
                image=base.copy()
                draw=ImageDraw.Draw(image)
                draw.text((565,14),f"{segment}    指令 {target:.2f} 米/秒",font=section,fill="white")
                draw.text((1017,16),f"{i*DT:05.2f} / 38.00 秒",font=body,fill="#c6d5df")
                for j,(_,poses,xy,angle,smooth) in enumerate(data):
                    q=poses[i]
                    state.qpos[:]=q
                    mujoco.mj_forward(model,state)
                    cam.lookat[:]=[q[0],q[1],.68]
                    renderer.update_scene(state,camera=cam,scene_option=view)
                    image.paste(Image.fromarray(renderer.render()),(640*j,109))
                    draw.text((j*640+191,71),f"实速 {smooth[i]:+.2f} 米/秒",font=body,fill="white")
                    draw.text((j*640+409,71),f"航向变化 {angle[i]:+.1f}°",font=body,fill="white")
                    draw.line(curves[j][:frame+1],fill=LIGHT[j],width=2)
                    draw.line(routes[j][:frame+1],fill=LIGHT[j],width=2)
                    xx,yy=routes[j][frame]
                    draw.ellipse((xx-3,yy-3,xx+3,yy+3),fill=LIGHT[j])
                draw.line((sx(i*DT),509,sx(i*DT),629),fill="#9babb5")
                proc.stdin.write(image.tobytes())
                if frame%250==0:
                    print(f"{frame}/950",flush=True)
        finally:
            proc.stdin.close()
            status=proc.wait()
    if status:
        raise RuntimeError(f"视频编码退出 {status}")
    pending.replace(path)


if __name__ == "__main__":
    series=[read_trace(g) for g in GROUPS]
    summary_plot(series)
    movie(series)
