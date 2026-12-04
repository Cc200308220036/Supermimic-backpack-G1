"""统一位置和方向的坐标系，汇总四朝向实测结果。"""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
OUT=Path(__file__).resolve().parent
parent=Path(json.loads((OUT.parent/'training-design.json').read_text())['initialize_from'])
exp=next(p for p in parent.parents if p.name.startswith('official-velocity-from'))
def main(output=OUT, highlight="step-002000"):
    font_manager.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    plt.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False})
    fig,axes=plt.subplots(2,3,figsize=(13,7.2))
    measured={}
    for path in [exp/'analysis-20261203-start-heading/mixed40000-cruise.npz',*sorted(output.glob('*-straight.npz'))]:
        name=parent.name if path.name.startswith('mixed') else path.name[:11]
        with np.load(path) as d:
            data=d['state'];goals=d['goals'];vel=d['velocity'];alive=d['survived'];heads=d['headings']
        res=[];measured[name]=res
        for j,gear in enumerate([.15,.3,.5,.75,1.25,2]):
            idx=(goals[:,0]==gear)&(goals[:,1:]==0).all(axis=1)
            qs=data[idx,:,:7].astype(float);vv=vel[idx].astype(float)
            assert len(qs)==4 and len(qs[0])==851
            w,x,y,z=qs[:,:,3:7].transpose(2,0,1);yaw=np.unwrap(np.arctan2(2*(w*z+x*y),1-2*(z*z+y*y)),axis=1);a=yaw[:,0];c=np.cos(a);s=np.sin(a)
            xy=qs[:,:,:2]-qs[:,:1,:2];f=xy[:,:,0]*c[:,None]+xy[:,:,1]*s[:,None];l=-xy[:,:,0]*s[:,None]+xy[:,:,1]*c[:,None]
            hdeg=np.degrees(yaw)
            rows=[]
            for k,h in enumerate(heads[idx]):
                dl=l[k,-1]-l[k,100];dx=f[k,-1]-f[k,100]
                rows.append(dict(heading=int(h),survived=bool(alive[idx][k]),first_yaw=hdeg[k,100]-hdeg[k,50],cruise_yaw=hdeg[k,-1]-hdeg[k,100],cross_m=dl,total_cross_m=l[k,-1]-l[k,50],cruise_course_deg=np.degrees(np.arctan2(dl,dx)),forward_m_s=vv[k,-600:,0].mean(),lateral_body_m_s=vv[k,100:,1].mean()))
            def avg(key,ab=False):
                vals=[r[key] for r in rows];return float(np.mean(np.abs(vals) if ab else vals))
            res.append(dict(gear=gear,mean_abs_cross_m=avg('cross_m',True),max_abs_cross_m=max(abs(r['cross_m']) for r in rows),mean_abs_first_yaw=avg('first_yaw',True),mean_abs_cruise_yaw=avg('cruise_yaw',True),mean_course=avg('cruise_course_deg'),mean_body_lateral=avg('lateral_body_m_s'),speed=avg('forward_m_s'),cases=rows))
            if name in (parent.name,highlight):
                label='起点 4 万轮' if name==parent.name else f'续训 {int(name[5:]):,} 轮';col='#3975a3' if name==parent.name else '#c25623';ax=axes.flat[j]
                for k in range(4):ax.plot(np.arange(751)*.02,l[k,100:]-l[k,100],c=col,alpha=.75,lw=1.1,label=label if k==0 else None)
                ax.set(title=f'{gear:.2f} 米/秒',xlabel='恒速段（秒）',ylabel='侧偏（米）');ax.axhline(0,lw=.5,c='black');ax.grid(alpha=.15);ax.legend(fontsize=8)
    fig.suptitle('15 秒直行：四个起始朝向，侧偏相对试验起始方向');fig.tight_layout();fig.savefig(output/'六档直行侧偏.png',dpi=140)
    (output/'straight-summary.json').write_text(json.dumps(measured,indent=2,allow_nan=False)+'\n')
    for n,v in measured.items():
        print(n,[(round(x['mean_abs_cross_m'],2),round(x['speed'],3),round(x['mean_abs_first_yaw'],1),round(x['mean_abs_cruise_yaw'],1),round(x['mean_body_lateral'],3),round(x['mean_course'],1)) for x in v])
if __name__=='__main__':main()
