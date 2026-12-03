from pathlib import Path
import json
import numpy as np
import mujoco
from evaluation import click_wall_button as click
from evaluation import visual_wall_buttons as v
v.wall.use_official_sources()
c,rep,refs,n=v.wall.setup(click.click_scene)
out=Path(__file__).resolve().parent
results=json.loads((out/'results.json').read_text())
hand=c.model.geom('robot/right_hand_collision').id
for label in ['original-low','old-low','new-low']:
 row=next(r for r in results if r['model']==label)
 with np.load(out/(label+'-selected_button.npz')) as a: poses=a['qpos']
 d=mujoco.MjData(c.model);tips=[];bodies=[]
 for q in poses:
  d.qpos[:]=q;mujoco.mj_forward(c.model,d)
  axis=d.geom_xmat[hand].reshape(3,3)[:,2]
  tips.append(d.geom_xpos[hand]+axis*np.sign(axis[0])*c.model.geom_size[hand,1])
  bodies.append(d.xpos[c.model.body('robot/torso_link').id].copy())
 start=round(row['switch_s']/.02); tips=np.array(tips);frame=start+119
 idx=start+np.argmin(np.linalg.norm(tips[start:]-[.28,0,.43],axis=1))
 print(label,'switch',poses[start,:3],'peak_ref_frame actualroot',poses[frame,:3], 'tip',tips[frame], 'closestframe',idx-start,'tip',tips[idx], 'hand radius',c.model.geom_size[hand,0])
