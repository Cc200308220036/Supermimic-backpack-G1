import numpy as np,mujoco
from evaluation import click_wall_button as click
from evaluation import visual_wall_buttons as v
v.wall.use_official_sources();c,r,refs,n=v.wall.setup(click.click_scene)
d=mujoco.MjData(c.model);hands=[c.model.geom('robot/'+s+'_hand_collision').id for s in ['left','right']]
for path in sorted(v.wall.REFS.glob('231019/low_button*.npz')):
 if '_M.' in path.name:continue
 with np.load(path) as p:
  pose=np.c_[p['root_pos_w'],p['root_quat_w'],p['joint_pos']];rot=v.wall.rotation(p['root_quat_w'][0]);heading=rot[:2,0]/np.linalg.norm(rot[:2,0]);tips=[]
  for q in pose:
   d.qpos[:7],d.qpos[c.qpos]=q[:7],q[7:];mujoco.mj_kinematics(c.model,d);pair=[]
   for hand in hands:
    ax=d.geom_xmat[hand].reshape(3,3)[:,2];pair.append(d.geom_xpos[hand]+ax*np.sign(ax[:2]@heading)*c.model.geom_size[hand,1])
   tips.append(pair)
  tips=np.array(tips);row=[]
  for side in range(2):
   forward=(tips[:,side,:2]-pose[0,:2])@heading;i=int(np.argmax(forward));row.append([round(forward[i],3),round(tips[i,side,2],3)])
  print(path.name,round(pose[:,2].min(),3),'left/right reach,height',row,flush=True)
