from pathlib import Path
import numpy as np,mujoco
from evaluation import click_wall_button as click
from evaluation import visual_wall_buttons as v
v.wall.use_official_sources()
c,r,refs,n=v.wall.setup(click.click_scene)
d=mujoco.MjData(c.model);hand=c.model.geom('robot/right_hand_collision').id
for path in sorted(v.wall.REFS.glob('231019/low_button*.npz')):
 if '_M.' in path.name:continue
 with np.load(path) as p:
  pose=np.c_[p['root_pos_w'],p['root_quat_w'],p['joint_pos']];tips=[]
  for q in pose:
   d.qpos[:7],d.qpos[c.qpos]=q[:7],q[7:];mujoco.mj_kinematics(c.model,d)
   ax=d.geom_xmat[hand].reshape(3,3)[:,2];tips.append(d.geom_xpos[hand]+ax*np.sign(ax[0])*c.model.geom_size[hand,1])
  tips=np.array(tips); rot=v.wall.rotation(p['root_quat_w'][0]); heading=rot[:2,0]/np.linalg.norm(rot[:2,0]); forward=(tips[:,:2]-pose[0,:2])@heading; i=int(np.argmax(forward));print(path.name,'frames',len(pose),'pelvis_min',round(pose[:,2].min(),2),'tip_height',round(tips[i,2],2),'reach',round(forward[i],2),'peak',i,flush=True)
