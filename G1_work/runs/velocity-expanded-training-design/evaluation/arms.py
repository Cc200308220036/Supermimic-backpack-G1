"""部署模型回放；同站姿、同指令，取起步、稳态与行走中变速。"""
import json,sys
from pathlib import Path
import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator
OUT=Path(__file__).resolve().parent
cfg=json.loads((OUT.parent/'training-design.json').read_text())
parent=Path(cfg['initialize_from'])
exp=next(p for p in parent.parents if p.name.startswith('official-velocity-from'))
analysis=exp/'analysis-20261203-start-heading'
sys.path.insert(0,str(analysis))
from analyze_assets import gait
from summarize_detail import geometry
def main(checkpoints=None, output=OUT, start_gears=()):
    if checkpoints is None:
        checkpoints = [parent, *sorted((OUT.parent/"arms").glob("logs/*/*/checkpoints/step-*"), reverse=True)]
    model,c,feet=gait.scene()
    goals,_=gait.navigation()
    # 沿用以往的起步、低速恒速、加速；另加一次行走中减速。
    goals=goals[:525].copy()
    goals=np.vstack([goals,np.c_[np.linspace(.75,.30,51)[1:],np.zeros((50,2))],np.tile([.30,0,0],(100,1))]).astype(np.float32)
    names=c.layout['joint_names']
    armidx=np.array([i for i,n in enumerate(names) if any(x in n for x in ('shoulder','elbow','wrist'))])
    ref=np.load(analysis/'matched-demonstrations.npz')
    demos=json.loads((analysis/'matched-demonstrations.json').read_text())
    rows={}
    for p in checkpoints:
        rt=ReferenceEvaluator(onnx.load(str(p/'policy_velocity.onnx')))
        def replay(commands):
            targets = []
            class Log:
                def run(self, *args):
                    action = rt.run(*args)
                    targets.append(c.offset + c.scale * action[0][0])
                    return action
            with np.load(gait.STANDING_POSE) as stance:
                initial = gait.load_start(model, c, stance, 0, False)
            return gait.run(model, c, feet, initial, Log(), commands), np.asarray(targets)

        t, target = replay(goals)
        assert not t['fell']
        q, vel = t['qpos'], t['velocity']
        if start_gears:
            wrists = [names.index(side + "_wrist_roll_joint") for side in ("left", "right")]
            records = {}
            for gear in start_gears:
                commands = goals[:125].copy()
                commands[75:, 0] = np.linspace(0, gear, 51)[1:]
                if np.array_equal(commands, goals[:125]):
                    poses, outputs, finished = q[:126], target[:125], True
                else:
                    motion, outputs = replay(commands)
                    poses, finished = motion["qpos"], not motion["fell"]
                records[f"{gear:.2f}"] = {
                    "完成起步": finished and len(poses) == 126,
                    "指令前速": commands[:len(outputs), 0].tolist(),
                    "左右腕实际角_含初态_度": np.rad2deg(poses[:, c.qpos[wrists]]).tolist(),
                    "左右腕输出目标角_度": np.rad2deg(outputs[:, wrists]).tolist(),
                }
            (output / (p.name + "-三档起步.json")).write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n")
        np.savez_compressed(output/(p.name+'-arms.npz'),qpos=q,velocity=vel,goal=goals,force=t['force'],slip=t['slip'],target=target)
        geom,foot,_=geometry(model,q)
        arms=np.degrees(q[:,c.qpos[armidx]])
        metrics={}
        for case,k in [('standing_start',75),('walking_acceleration',275),('steady',175),('walking_deceleration',525)]:
            window=slice(k,k+51)
            row={'span':[k,k+50],'arm_names':[names[i] for i in armidx],'arm_mean_deg':arms[window].mean(0).tolist(),'half_second_deg':arms[k+25].tolist(),'elbow_bend_deg':geom[window][:,[0,5]].mean(0).tolist(),'upper_arm_elev_deg':geom[window][:,[1,6]].mean(0).tolist(),'v_mean':float(vel[k:k+50,0].mean()),'target_tracking_rms_deg':float(np.sqrt(np.mean((np.degrees(target[k:k+50,armidx])-arms[k+1:k+51])**2)))}
            if case in ('standing_start','walking_acceleration'):
                demo=ref[case+'_0_qpos']; dg,df,_=geometry(model,demo)
                refarm=np.degrees(demo[:,c.qpos[armidx]])
                row['demo_source']=next(x['source'] for x in demos if x['case']==case and x['rank']==0)
                row['arm_rms_deg']=float(np.sqrt(np.mean((arms[window]-refarm)**2)))
                row['elbow_mae_deg']=float(np.abs(geom[window][:,[0,5]]-dg[:,[0,5]]).mean())
                row['demo_bend_deg']=dg[:,[0,5]].mean(0).tolist()
                row['demo_v_rmse']=float(np.sqrt(np.mean((np.interp(np.arange(1,51)*.02,[-.2,0,.2,.4,.6,.8,1],ref[case+'_0_velocity'][:,0])-vel[k:k+50,0])**2)))
            metrics[case]=row
        rows[p.name]=metrics
        (output/'arm-measures.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False)+'\n')
        print(p.name,flush=True)
if __name__=='__main__':main()
