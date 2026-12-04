"""用本轮和起点的部署回放，对照同阶段示范；生成正面和侧面慢放。"""
import json,subprocess
import numpy as np
from PIL import Image,ImageDraw
from arms import OUT,analysis,gait,geometry
from render_detail import View,record
from analyze_assets import heading
def main():
    model,c,_=gait.scene(); view=View(model)
    logs=[np.load(OUT/(n+'-arms.npz')) for n in ['step-040000','step-002000']]
    demos=np.load(analysis/'matched-demonstrations.npz')
    normal=OUT.parents[2]/'data/normal-forward-walk'
    row=next(r for r in json.loads((normal/'selection.json').read_text())['clips'] if r['clip_id']=='bones_walk_ff_start_180_R_slow_001__A445_00125_00425')
    with np.load(normal/row['path']) as f:
        assert list(f['joint_names'])==c.layout['joint_names']
        joint=f['joint_pos'];ref=np.zeros((len(joint),model.nq));ref[:,:3]=f['root_pos_w'];ref[:,3:7]=f['root_quat_w'];ref[:,c.qpos]=joint
        a=heading(ref[:,3:7]);v=f['root_lin_vel_w'][:,:2];vf=v[:,0]*np.cos(a)+v[:,1]*np.sin(a)
    def lead(q):
        feet=geometry(model,q)[1]; df=feet[:,0,:2]-feet[:,1,:2];h=heading(q[:,3:7]);return df[:,0]*np.cos(h)+df[:,1]*np.sin(h)
    ref_lead=lead(ref);sim_leads=[lead(d['qpos'][175:226]) for d in logs]
    offset=min(range(len(ref)-50),key=lambda j:sum(np.mean((lead_x-ref_lead[j:j+51])**2) for lead_x in sim_leads))
    refsteady=ref[offset:offset+51];vsteady=vf[offset:offset+51]
    ai=c.qpos[[i for i,j in enumerate(c.layout['joint_names']) if any(a in j for a in ('wrist','elbow','shoulder'))]]
    def arm_metrics(q,f):
        g=geometry(model,q)[0]; h=geometry(model,f)[0]
        return dict(rms=float(np.sqrt(np.mean(np.degrees(q[:,ai]-f[:,ai])**2))),elbow_mae=float(np.abs((g-h)[:,[0,5]]).mean()))
    measured={'steady_source':row['clip_id'],'steady_start_frame_in_clip':offset,'steady_demo_speed':float(vsteady.mean()),'steady':[arm_metrics(d['qpos'][175:226],refsteady) for d in logs]}
    cases=[('静止起步  0 → 0.30',75,'standing_start'),('慢走恒速  0.30',175,'steady'),('行走中加速  0.30 → 0.75',275,'walking_acceleration'),('行走中减速  0.75 → 0.30',525,'walking_deceleration')]
    W,H=1200,870; size=(396,355)
    proc=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r','25','-i','-','-an','-c:v','libx264','-preset','veryfast','-threads','2','-crf','18','-pix_fmt','yuv420p',str(OUT/'低速手臂正侧慢放.mp4')],stdin=subprocess.PIPE)
    try:
        for label,k,key in cases:
            demo=refsteady if key=='steady' else (demos[key+'_0_qpos'] if key+'_0_qpos' in demos else None)
            for i in range(0,51,2):
                n=k+i
                im=Image.new('RGB',(W,H),'#12232e');dr=ImageDraw.Draw(im)
                def txt(x,y,st,font=19,color='#e6edf1'):
                    dr.text((x,y),st,font=record.font(font),fill=color)
                txt(12,4,f'{label} 米/秒     阶段内 {i*.02:.2f} 秒     仿真 {n*.02:.2f} 秒     ½ 速度',25)
                for j,name in enumerate(['起点 · 4 万轮','本轮 · 2,000 轮','自然动作示范']):
                    x=400*j;txt(x+8,53,name,22,'#f7cc93')
                    if j<2:
                        d=logs[j];q=d['qpos'][n];act=d['velocity'][n-10:n,0].mean();goal=d['goal'][n-1,0]
                        txt(x+8,90,f'指令 {goal:.2f}　前向实速 {act:.2f} m/s')
                    elif demo is not None:
                        q=demo[i]
                        act=vsteady[i] if key=='steady' else np.interp(i*.02,[-.2,0,.2,.4,.6,.8,1],demos[key+'_0_velocity'][:,0]);txt(x+8,90,f'示范前向速度 {act:.2f} m/s')
                    else:
                        txt(x+8,90,'本段仅比较两份部署模型');continue
                    for h,front in enumerate([True,False]):
                        y=125+h*365;im.paste(view.frame(q,front).resize(size),(x,y));txt(x+8,y+4,'正面' if front else '侧面')
                txt(12,845,'模型实速：最近 0.2 秒均值。自然片段用于姿态参照，左右脚相位可能有差异。',16)
                for _ in range(2):proc.stdin.write(im.tobytes())
                if i in (0,10,26,50):im.save(OUT/f'{key}-{i:02d}.jpg',quality=87)
    finally:
        proc.stdin.close();status=proc.wait();view.renderer.close()
    assert status==0
    (OUT/'steady-demo.json').write_text(json.dumps(measured,ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__':main()
