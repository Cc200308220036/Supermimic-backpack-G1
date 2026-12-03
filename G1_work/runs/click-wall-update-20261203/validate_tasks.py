"""相同墙面与初始条件下核对两份模型的按键表现。"""
import importlib.util
import json
from pathlib import Path
import sys
import mujoco
import torch
from evaluation import click_wall_button as click
from evaluation import visual_wall_buttons as visual
visual.wall.use_official_sources()
from evaluation.reference_walk import WalkingLibrary
from deploy.play_official_comparison import RUN
out=Path(__file__).resolve().parent
which=sys.argv[1:]
torch.set_num_threads(2)
c,rep,refs,n=visual.wall.setup(click.click_scene)
old=c.session
point=RUN/'official-velocity-from-080000-proprio10/navigation-mixed-50000/logs/SuperMimic-GenCoord-G1/2026-12-03_00-44-21/checkpoints/step-050000'
new=visual.wall.load_motion_actor(point,c,rep)
lib=WalkingLibrary(c,RUN/'data/motions.jsonl')
results=[]
if (out/'results.json').exists(): results=json.loads((out/'results.json').read_text())
trials=[('old-low',old,.43,1.39),('new-low',new,.43,1.39),('old-middle',old,.85,1.39),('new-middle',new,.85,1.39),('old-high',old,1.30,1.39),('new-high',new,1.30,1.39)]
trials += [('new-near', new, .85, .8), ('new-far', new, .85, 4.)]
if 'original' in which:
 spec=importlib.util.spec_from_file_location('original_visual',out/'original_visual.py')
 original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
 trials=[('original-low',old,.43,1.39)]
else: original=None
with mujoco.Renderer(c.model,visual.HEIGHT,visual.WIDTH) as renderer:
 for name,actor,height,distance in trials:
  if which and name not in which and original is None: continue
  v=original or visual
  camera=v.ButtonCamera(renderer,c.model)
  c.session=actor
  c.model.body(click.BUTTON).pos[1:]=[0,height]
  c.model.geom(click.BUTTON+'_mount').pos[1:]=[0,height]
  start=(click.WALL_X-distance,click.START[1])
  steps=v.episode_steps(c,rep,refs,n,lib,camera,name,start,click.BUTTON,out,buttons=(click.BUTTON,),align_first=True)
  try:
   while True: next(steps)
  except StopIteration as done:
   row=done.value
  row.update(model=name,distance=distance,height=height)
  print(json.dumps(row,ensure_ascii=False),flush=True)
  results=[r for r in results if r['model']!=name]+[row]
  (out/'results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n')
