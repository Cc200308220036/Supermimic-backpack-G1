"""四个朝向、六档直行和走停，沿用旧评测的起始姿态和接触判据。"""
from pathlib import Path
import json,sys
import numpy as np
import torch
OUT=Path(__file__).resolve().parent
cfg=json.loads((OUT.parent/'training-design.json').read_text())
parent=Path(cfg['initialize_from'])
exp=next(p for p in parent.parents if p.name.startswith('official-velocity-from'))
sys.path.insert(0,str(exp/'analysis-20261203-start-heading'))
from replay_cruise import old
c=old.controls
names=sorted((OUT.parent/'arms').glob('logs/*/*/checkpoints/step-*'),reverse=True)
@torch.inference_mode()
def main(checkpoints=names, output=OUT, repeat_parent=True):
    device=c.setup_device('cuda:0'); torch.set_num_threads(1)
    actor,rep,_=c.evaluation_actor(c.STANDING_POSE,c.DISTILLATION_CHECKPOINTS/'step-080000',device)
    cmds=np.array(old.CRUISE); goals=np.tile(cmds,(4,1)); heads=np.repeat(c.HEADINGS,len(cmds))
    sim=c.SpeedSimulation(c.STANDING_POSE,goals,heads,device,foot_contacts=True)
    try:
        for path in checkpoints:
            actor.load_state_dict(c.load_actor(path/'actor.pt'),strict=True)
            s=sim.reset(); state=[s[:,:7].clone()]; alive=torch.ones(len(goals),dtype=torch.bool,device=device); v=[]; target=sim.goal.new_tensor(goals)
            for i in range(850):
                sim.goal.copy_(target*np.clip((i-49)/50,0,1))
                s=sim.advance(actor,rep,s,alive);state.append(s[:,:7].clone());v.append(sim.measured_velocity(s))
            np.savez_compressed(output/(path.name+'-straight.npz'),state=torch.stack(state,1).cpu().numpy(),velocity=torch.stack(v,1).cpu().numpy(),goals=goals,headings=heads,survived=alive.cpu().numpy())
            print(path.name,'straight',flush=True)
    finally:sim.env.close()
    gears=np.tile([0,*old.GEARS],4); heads=np.repeat(c.HEADINGS,7)
    sim=c.SpeedSimulation(c.STANDING_POSE,np.zeros((len(gears),3)),heads,device,foot_contacts=True)
    try:
        for path in [*checkpoints, *([parent] if repeat_parent else [])]:
            actor.load_state_dict(c.load_actor(path/'actor.pt'),strict=True)
            result = c.keyboard_test(sim,actor,rep,gears,heads)
            (output/(path.name+'-stops.json')).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
            print(path.name,'stops',flush=True)
    finally:sim.env.close()
if __name__=='__main__':main()
