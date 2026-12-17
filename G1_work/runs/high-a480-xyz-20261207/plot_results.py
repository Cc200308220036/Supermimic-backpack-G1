"""绘制完成测量的离散坐标和单轴边界。"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
CENTER = (.430, -.060, .5498)
COLORS = ["#087b67", "#d48324", "#9c4054", "#727e8b"]
SHAPES = ["o", "^", "x", "s"]
LABELS = ["通过，墙板接触力为零", "通过，有墙板接触", "未通过", "入口选择其他动作"]


def category(row):
    if row["status"] == "通过":
        return int(row["wall_N"] > 0)
    if row["status"] == "选中其他动作" or "high_button_push_001__A483" in row.get("reason", ""):
        return 3
    return 2


def plot_points(ax, rows, xy, size):
    for group in range(4):
        pts = [xy(row["xyz"]) for row in rows if category(row) == group]
        if pts:
            x,y=zip(*pts)
            ax.scatter(x,y,c=COLORS[group],marker=SHAPES[group],s=size,linewidths=1.5,zorder=3)


if __name__ == "__main__":
    font_manager.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    plt.rcParams.update({"font.family":"Noto Sans CJK JP", "axes.unicode_minus":False,"font.size":11})
    rows = [json.loads(l) for l in (ROOT/"samples.jsonl").open()]
    fig=plt.figure(figsize=(15,9.4))
    panes=fig.add_gridspec(2,3,left=.07,right=.98,bottom=.09,top=.83,hspace=.42,wspace=.28)
    fig.suptitle("高位 A480 按键动作的仿真实测点",y=.975,fontsize=20)
    handles=[Line2D([0],[0],marker=m,color=c,linestyle="None",markersize=8,label=l) for m,c,l in zip(SHAPES,COLORS,LABELS)]
    fig.legend(handles=handles,loc="upper center",bbox_to_anchor=(.5,.927),ncol=4,frameon=False)
    for j,z in enumerate((.46,.50,.5498,.60,.68)):
        ax=fig.add_subplot(panes[j//3,j%3])
        points=[r for r in rows if r["xyz"][2] == z and .335<=r["xyz"][0]<=.515 and -.19<=r["xyz"][1]<=.18]
        plot_points(ax,points,lambda p:(p[0],p[1]),54)
        ax.set(xlim=(.333,.522),ylim=(-.20,.19),title=f"Z = {z:g} 米",xlabel="X 向前（米）",
               xticks=[.35,.39,.43,.47,.51],yticks=[-.18,-.12,-.06,0,.06,.12,.18])
        if j in (0,3): ax.set_ylabel("Y 向左（米）")
        ax.grid(color="#dce3e5",lw=.7)
    lines=panes[1,2].subgridspec(3,1,hspace=.75)
    for j,axis in enumerate("XYZ"):
        ax=fig.add_subplot(lines[j,0])
        pts=[r for r in rows if all(r["xyz"][k]==CENTER[k] for k in range(3) if k!=j)]
        for r in pts:
            g=category(r)
            ax.scatter([r["xyz"][j]],[{0:2,1:1,2:0,3:0}[g]],s=21,c=COLORS[g],marker=SHAPES[g],linewidths=1.2,zorder=3)
        ax.set(ylim=(-.55,2.55),yticks=[],ylabel=axis)
        if j==0: ax.set_title("从参照点单独改变一轴（米）")
        ax.grid(axis="x",color="#dce3e5",lw=.6)
    fig.text(.5,.017,"参照坐标为 (0.430, −0.060, 0.5498) 米。空白表示未采样，水平切片局部放大。",ha="center")
    fig.savefig(ROOT/"workspace.png",dpi=165,facecolor="white")
