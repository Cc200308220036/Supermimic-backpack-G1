import json
from pathlib import Path
import numpy as np
import mujoco
import torch
from evaluation import click_wall_button as click
from evaluation import visual_wall_buttons as visual
visual.wall.use_official_sources()
from evaluation.reference_walk import WalkingLibrary
from deploy.play_official_comparison import RUN
out=Path(__file__).resolve().parent
torch.set_num_threads(2)
c,rep,refs,decimation=visual.wall.setup(click.click_scene)
lib=WalkingLibrary(c,RUN/'data/motions.jsonl')
for name in visual.TARGETS:
 r=visual.Reach(c,refs[name])
 print(name,'peak',r.peak,'frames',len(r.ref.pose),'height',r.height,'hand reach from start',r.tips[r.peak]-r.ref.pose[0,:3],flush=True)
 geoms=[i for i in range(c.model.ngeom) if c.model.geom(i).name.startswith('robot/') and c.model.geom_contype[i] and i!=r.hand]
 maximum=[]
 for pose in r.ref.pose:
  r.d.qpos[:7],r.d.qpos[c.qpos]=pose[:7],pose[7:]
  mujoco.mj_forward(c.model,r.d)
  ext=r.d.geom_xpos[geoms,0]+c.model.geom_rbound[geoms]-r.ref.pose[0,0]
  at=int(ext.argmax());maximum.append((float(ext[at]),c.model.geom(geoms[at]).name))
 print('sphere upper',max(maximum),flush=True)
c.model.body(click.BUTTON).pos[1:]=(0,.37)
c.model.geom(click.BUTTON+'_mount').pos[1:]=(0,.37)
with mujoco.Renderer(c.model,visual.HEIGHT,visual.WIDTH) as renderer:
 camera=visual.ButtonCamera(renderer,c.model)
 task=visual.episode_steps(c,rep,refs,decimation,lib,camera,'original-low',click.START,click.BUTTON,out,buttons=(click.BUTTON,),align_first=True)
 try:
  while True: next(task)
 except StopIteration as done:
  result=done.value
  print(json.dumps(result,ensure_ascii=False),flush=True)
  (out/'original-low.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
