from contextlib import ExitStack
from pathlib import Path
import json
import glfw,mujoco,numpy as np,torch
from PIL import Image
from evaluation import click_wall_button as click
v=click.visual
v.wall.use_official_sources()
from evaluation.reference_walk import WalkingLibrary
from deploy.play_official_comparison import RUN
out=Path(__file__).resolve().parent
torch.set_num_threads(2)
c,rep,refs,n=v.wall.setup(click.click_scene)
point=RUN/'official-velocity-from-080000-proprio10/navigation-mixed-50000/logs/SuperMimic-GenCoord-G1/2026-12-03_00-44-21/checkpoints/step-050000'
actors=[('导航接续 5 万轮 · 累计 20.5 万',v.wall.load_motion_actor(point,c,rep)),('纯动作 14 万轮',c.session)]
lib=WalkingLibrary(c,RUN/'data/motions.jsonl')
with ExitStack() as stack:
 stack.callback(glfw.terminate)
 renderer=stack.enter_context(mujoco.Renderer(c.model,v.HEIGHT,v.WIDTH))
 s=click.ClickSession(c,rep,refs,n,lib,v.ButtonCamera(renderer,c.model),actors,1.5)
 w=stack.enter_context(click.NativeWindow(s))
 def render():
  glfw.poll_events();w.next_panel=0;w.render();glfw.swap_buffers(w.window)
 render()
 assert glfw.get_window_attrib(w.window,glfw.VISIBLE)
 assert glfw.get_framebuffer_size(w.window)==(1920,1080)
 # 点击机载画面中的墙面投影，核对像素到墙面位置的转换。
 cam=c.model.camera(click.HEAD).id
 point=np.array([click.WALL_X,0,.43])
 local=s.data.cam_xmat[cam].reshape(3,3).T@(point-s.data.cam_xpos[cam])
 f=v.HEIGHT/(2*np.tan(np.deg2rad(c.model.cam_fovy[cam]/2)))
 u=(v.WIDTH-1)/2+f*local[0]/(-local[2]);y=(v.HEIGHT-1)/2-f*local[1]/(-local[2])
 px=w.main_width+(20+u)*w.panel_scale;py=(335+y)*w.panel_scale
 glfw.set_cursor_pos(w.window,px,py)
 w.on_button(w.window,glfw.MOUSE_BUTTON_LEFT,glfw.PRESS,0)
 w.on_button(w.window,glfw.MOUSE_BUTTON_LEFT,glfw.RELEASE,0)
 np.testing.assert_allclose(s.selection,(0,.43),atol=.015)
 w.on_key(w.window,glfw.KEY_B,0,glfw.PRESS,0);assert s.weight==1 and c.session is actors[1][1]
 w.on_key(w.window,glfw.KEY_B,0,glfw.PRESS,0);assert s.weight==0
 w.on_key(w.window,glfw.KEY_RIGHT_BRACKET,0,glfw.PRESS,0);assert s.distance==1.6
 w.on_key(w.window,glfw.KEY_ENTER,0,glfw.PRESS,0);s.step();s.step();assert s.data.time>0
 w.on_key(w.window,glfw.KEY_SPACE,0,glfw.PRESS,0);t=s.data.time;s.step();assert s.data.time==t
 w.on_key(w.window,glfw.KEY_R,0,glfw.PRESS,0);assert s.data.time==0 and s.state=='ready'
 before=w.camera.distance;w.on_scroll(w.window,0,1);assert w.camera.distance<before
 w.on_key(w.window,glfw.KEY_C,0,glfw.PRESS,0)
 w.on_key(w.window,glfw.KEY_F11,0,glfw.PRESS,0);render();assert w.fullscreen
 full=glfw.get_framebuffer_size(w.window)
 w.on_key(w.window,glfw.KEY_F11,0,glfw.PRESS,0);render();assert not w.fullscreen
 w.render();fw,fh=glfw.get_framebuffer_size(w.window)
 rgb=np.empty((fh,fw,3),np.uint8);mujoco.mjr_readPixels(rgb,None,mujoco.MjrRect(0,0,fw,fh),w.context)
 Image.fromarray(rgb[::-1]).save(out/'native-window.png')
 result=dict(size=[fw,fh],fullscreen_size=list(full),visible=True,button_selection=s.selection,
             models=[a[0] for a in actors],distance_m=s.distance,
             checked=['选点','B 切换','墙距调整','开始','暂停','复位','缩放','全屏'])
 (out/'window-check.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
 print(result,flush=True)
