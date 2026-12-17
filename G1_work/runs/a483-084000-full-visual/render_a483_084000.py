import json,sys,subprocess,math
from pathlib import Path
from unittest.mock import patch
import mujoco,numpy as np
from scipy.spatial.transform import Rotation
from PIL import Image,ImageDraw,ImageFont
from button_fixture import align_sim, fixed_button, nominal_placement, add_fixture, BUTTON
import button_fixture

root=Path(sys.argv[1])
run=root/'run'
summary=json.loads((run/'summary.json').read_text())
old,orientation=nominal_placement()
placement=json.loads((run/'placement.json').read_text())['new']
def fixed_wall(spec,*,placement,orientation):
    add_fixture(spec,placement=placement,orientation=orientation)
    dx=placement['face_x_local_m']-old['face_x_local_m']
    spec.geom('wall').pos[0]-=dx
    mount=spec.geom(BUTTON+'_mount')
    mount.pos[0]-=dx/2
    mount.size[1]-=dx/2
with fixed_button(placement,orientation),patch.object(button_fixture,'add_fixture',fixed_wall),patch.object(align_sim.scene,'BUNDLE',align_sim.a483.HERE/'assets/standing.npz'):
    _,c,*_=align_sim.scene.build_scene()
model=c.model
data=mujoco.MjData(model)
z=np.load(run/'physics.npz'); btn=np.load(run/'button.npz')
t=z['time_s']; q=z['qpos']; phases=z['phase']; support=z['support_n']
assert q.shape[1]==model.nq,(q.shape,model.nq)
print('phases',list(dict.fromkeys(phases)),flush=True)
w,h=960,540
renderer=mujoco.Renderer(model,height=h,width=w)
cam=mujoco.MjvCamera()
cam.type=mujoco.mjtCamera.mjCAMERA_FREE
cam.azimuth=65+placement['yaw_deg']
cam.elevation=-10
cam.distance=2.65
cam.lookat[:]=[q[-1,0]+.25,q[-1,1],1.0]
fps=25
video=root/'084000-A483-full-process.mp4'
cmd=['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h}','-r',str(fps),'-i','-','-c:v','libx264','-preset','fast','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(video)]
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',19)
small=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
stage_labels = dict(zip(dict.fromkeys(phases), (
    "Suspended | control handover",
    "Suspended | move to reference first frame",
    "Suspended | check first-frame alignment",
    "Hold first frame | lower to ground",
    "Feet down | hold partial hoist support",
    "Blend policy in | maintain hoist support",
    "Gradually unload hoist | stay on first frame",
    "Verify unsupported standing",
    "Independent stance stable | wait for motion start",
    "Policy playback | A483 high button press",
    "Retract hand | hold final stance",
), strict=True))
def label(phase):
    return stage_labels[phase]
with subprocess.Popen(cmd,stdin=subprocess.PIPE) as ff:
    for j in range(math.floor(t[-1]*fps)+1):
        ts=j/fps
        i=min(int(np.searchsorted(t,ts)),len(t)-1)
        k=min(int(np.searchsorted(btn['time_s'],ts)),len(btn['time_s'])-1)
        data.qpos[:]=q[i]
        mujoco.mj_forward(model,data)
        renderer.update_scene(data,camera=cam)
        image=Image.fromarray(renderer.render())
        screen=ImageDraw.Draw(image)
        screen.rectangle((0,0,w,75),fill=(18,25,35))
        screen.text((18,9),f'084000  /  G1 Backpack  /  A483 high button press',font=font,fill='white')
        screen.text((18,39),f'{ts:05.2f} s   {label(str(phases[i]))}',font=small,fill=(124,213,255))
        screen.rectangle((0,h-43,w,h),fill=(18,25,35))
        screen.text((18,h-33),f'Simulated hoist support: {support[i]:6.1f} N     Button travel: {max(0,btn["travel_m"][k]*1000):5.1f} mm     Right hand contact: {btn["hand_force_n"][k]:5.1f} N',font=small,fill='white')
        ff.stdin.write(image.tobytes())
    ff.stdin.close()
    if ff.wait(): raise RuntimeError('ffmpeg failed')
renderer.close()
print(video,flush=True)

