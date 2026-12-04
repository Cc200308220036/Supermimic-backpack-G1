"""从原始逐帧位置和骨盆方向绘制等比例俯视回放。"""
from pathlib import Path
import json,subprocess
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from summarize import OUT,exp
def main():
    data=[]
    for f in [exp/'analysis-20261203-start-heading/mixed40000-cruise.npz',OUT/'step-002000-straight.npz']:
        d=np.load(f);tracks=[]
        for gear in [.30,.75,2.0]:
            sel=np.where((d['headings']==0)&(d['goals']==[gear,0,0]).all(1))[0].item()
            q=d['state'][sel,:,:7];w,x,y,z=q[:,3:7].T;a=np.unwrap(np.arctan2(2*(w*z+x*y),1-2*(z*z+y*y)))
            v=q[:,:2]-q[100,:2];x,y=v.T;c,s=np.cos(a[0]),np.sin(a[0]);tracks.append((np.c_[c*x+s*y,-s*x+c*y],a-a[0],d['velocity'][sel,:,0]))
        data.append(tracks)
    font=lambda s:ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',s)
    lg,sm=font(25),font(18)
    proc=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','1000x760','-r','25','-i','-','-an','-c:v','libx264','-threads','2','-preset','veryfast','-pix_fmt','yuv420p',str(OUT/'直行轨迹俯视回放.mp4')],stdin=subprocess.PIPE)
    colors=['#71bafa','#ffc36b']
    try:
        for k in range(100,851,2):
            im=Image.new('RGB',(1000,760),'#11232e');dr=ImageDraw.Draw(im)
            def txt(x,y,v,col='white',f=sm):dr.text((x,y),v,font=f,fill=col)
            txt(18,10,f'零转向直行   ·   恒速段 {(k-100)*.02:05.2f} / 15 秒   ·   起始朝向 0°',f=lg)
            txt(18,53,'俯视图：向右为指令方向，向上为左偏；箭头表示机体朝向；每行横纵等比例。')
            for j,gear in enumerate([.30,.75,2.]):
                top=95+215*j; origin=(65,top+134 if j!=2 else top+164); scale=[112,65,25][j]
                def pt(v):return (origin[0]+float(v[0])*scale,origin[1]-float(v[1])*scale)
                txt(16,top,f'指令  {gear:.2f} m/s'); dr.line([origin,(955,origin[1])],fill='#58717c',width=1)
                for a in range(0,int(850/scale),1 if j!=2 else 5):
                    x0,y0=pt([a,0]);dr.line((x0,y0-3,x0,y0+3),fill='#91a7af');txt(x0,y0+5,f'{a}m','#99acb5')
                for z in range(2):
                    traj,angle,velocity=data[z][j];pos=[pt(v) for v in traj[100:k+1:2]]
                    if len(pos)>1:dr.line(pos,fill=colors[z],width=3)
                    x0,y0=pos[-1]; a=angle[k]; dr.ellipse((x0-3,y0-3,x0+3,y0+3), fill=colors[z]); dr.line((x0,y0,x0+18*np.cos(a),y0-18*np.sin(a)),fill=colors[z],width=4)
                    txt(220+z*380,top,('起点' if z==0 else '本轮')+f'  实速 {velocity[k-10:k].mean():.2f}  侧偏 {traj[k,1]:+.2f} m',colors[z])
            proc.stdin.write(im.tobytes())
    finally:proc.stdin.close();assert proc.wait()==0
if __name__=='__main__':main()
