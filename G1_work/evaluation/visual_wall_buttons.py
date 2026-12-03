"""从机载彩色与深度图选择按钮，用视觉目标生成动作分支的参考动作。"""

import argparse
from functools import partial
from pathlib import Path

from evaluation import wall_buttons as wall

import mujoco
import numpy as np
from scipy import ndimage
import torch


WIDTH, HEIGHT, FOV = 384, 288, 96.
TARGETS = ("low", "middle", "high")
# 场景与出发位置只交给仿真器。每种布置均执行三条同样的选键指令。
SCENES = (
    ("near", (-1.05, -0.14), 0.34, ((0.02, .37), (.13, .85), (-.09, 1.29))),
    ("far", (-1.92, 0.16), 0.62, ((-.18, .31), (-.14, .76), (.12, 1.34))),
    ("shifted", (-1.05, -0.14), 0.34, ((-.14, .41), (-.17, .91), (.17, 1.24))),
)


def scene(spec, x, centers):
    pads = {key: (*center, None) for key, center in zip(TARGETS, centers, strict=True)}
    wall.add_wall(spec, wall_x=x, pads=pads)
    add_head_camera(spec)


def add_head_camera(spec):
    angle = np.deg2rad(18)
    spec.body("robot/torso_link").add_camera(
        name="head_rgbd", pos=[.13, 0, .43], fovy=FOV,
        xyaxes=[0, -1, 0, np.sin(angle), 0, np.cos(angle)])


class ButtonCamera:
    def __init__(self, renderer, model):
        self.renderer, self.camera = renderer, model.camera("head_rgbd").id
        self.view = mujoco.MjvOption()
        self.view.sitegroup[:] = 0
        self.view.geomgroup[3:] = 0
        self.focal = HEIGHT / (2 * np.tan(np.deg2rad(FOV / 2)))

    def read(self, data):
        self.renderer.update_scene(data, self.camera, scene_option=self.view)
        rgb = self.renderer.render()
        self.renderer.enable_depth_rendering()
        try:
            depth = self.renderer.render()
        finally:
            self.renderer.disable_depth_rendering()
        r, g, b = rgb.astype(float).transpose(2, 0, 1)
        labels, _ = ndimage.label((r > 55) & (r > 1.8*g) & (r > 1.8*b))
        pose = data.cam_xmat[self.camera].reshape(3, 3)
        origin = data.cam_xpos[self.camera]

        def unproject(cols, rows):
            z = depth[rows, cols]
            xyz = np.column_stack(((cols - (WIDTH-1)/2)*z/self.focal,
                                   ((HEIGHT-1)/2 - rows)*z/self.focal, -z))
            return xyz @ pose.T + origin

        observations = []
        for i, box in enumerate(ndimage.find_objects(labels), 1):
            yy, xx = np.nonzero(labels[box] == i)
            if len(xx) < 5:
                continue
            yy, xx = yy + box[0].start, xx + box[1].start
            center = np.median(unproject(xx, yy), axis=0)
            # 键帽周围墙面的深度给出接近方向。
            radius = max(3, int(max(np.ptp(xx), np.ptp(yy))))
            a = np.arange(20) * np.pi / 10
            # 在键帽轴座外侧取两圈墙面深度，保留低位目标的平面观测。
            rings = radius * np.array([1.5, 2.0])[:, None]
            u = np.rint(xx.mean() + rings*np.cos(a)).astype(int).ravel()
            v = np.rint(yy.mean() + rings*np.sin(a)).astype(int).ravel()
            valid = (u >= 0) & (v >= 0) & (u < WIDTH) & (v < HEIGHT)
            rim = unproject(u[valid], v[valid])
            rim = rim[np.linalg.norm(rim - center, axis=1) < .24]
            normal = None
            if len(rim) >= 8:
                _, singular, axes = np.linalg.svd(rim - rim.mean(0), full_matrices=False)
                if singular[1] > .015 and singular[-1] < .15 * singular[1] and abs(axes[-1, 2]) < .2:
                    normal = axes[-1, :2].copy()
                    normal *= np.sign(normal @ (center-origin)[:2]) / np.linalg.norm(normal)
            observations.append((center, normal, (int(xx.mean()), int(yy.mean()))))
        return rgb, observations


def rotation_z(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])


class Reach:
    """按测得的键面位置修改右臂未来参考帧。运动学计算使用独立的机器人状态。"""

    def __init__(self, c, ref):
        squatting = np.min(ref.pose[:, 2]) < ref.pose[0, 2] - .25
        self.c, self.ref = c, ref
        self.d = mujoco.MjData(c.model)
        self.arm = np.array([i for i, name in enumerate(c.layout["joint_names"])
                             if name.startswith(("right_shoulder", "right_elbow", "right_wrist"))])
        self.hand = c.model.geom("robot/right_hand_collision").id
        self.body = c.model.geom_bodyid[self.hand]
        self.jac = np.empty((3, c.model.nv))
        self.tips = []
        body_front = -np.inf
        geoms = [g for g in range(c.model.ngeom) if c.model.geom(g).name.startswith("robot/")
                 and c.model.geom_contype[g] and g != self.hand]
        for pose in ref.pose:
            self.d.qpos[:7], self.d.qpos[c.qpos] = pose[:7], pose[7:]
            self.tips.append(self.tip())
            if squatting:
                for geom in geoms:
                    size = c.model.geom_size[geom]
                    direction = self.d.geom_xmat[geom].reshape(3, 3)[0]
                    kind = c.model.geom_type[geom]
                    if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
                        extent = size[0] + size[1]*abs(direction[2])
                    elif kind == mujoco.mjtGeom.mjGEOM_BOX:
                        extent = abs(direction) @ size
                    elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
                        extent = size[0]
                    else:
                        extent = c.model.geom_rbound[geom]
                    body_front = max(body_front, self.d.geom_xpos[geom, 0]+extent-ref.pose[0, 0])
        self.tips = np.asarray(self.tips)
        self.peak = int(np.argmax(self.tips[:, 0]))
        self.height = self.tips[self.peak, 2]
        self.hand_y = float(self.tips[self.peak, 1] - ref.pose[0, 1])
        self.stand_off = float(self.tips[self.peak, 0] - ref.pose[0, 0]
                               + c.model.geom_size[self.hand, 0] - .020)
        if squatting:
            # 给整段身体碰撞形状留 4 厘米墙面间隔，并扣除键面凸出距离。
            self.stand_off = float(body_front + .04 - (wall.WALL_X-wall.FACE_X))
        self.start_joints = None
        self.joint_correction = np.zeros(29)
        self.rotation_correction = np.eye(3)
        self.bias = np.zeros(3)

    def begin(self, data):
        self.start_joints = data.qpos[self.c.qpos].copy()

    def tip(self):
        mujoco.mj_kinematics(self.c.model, self.d)
        axis = self.d.geom_xmat[self.hand].reshape(3, 3)[:, 2]
        length = self.c.model.geom_size[self.hand, 1]
        return self.d.geom_xpos[self.hand] + axis*np.sign(axis[0])*length

    def weight(self, frames):
        # 伸手和收手各用约一秒平滑过渡，中间短暂停留。
        blend = np.clip(1 - np.maximum(0., np.abs(frames-self.peak)-12)/48, 0, 1)
        return blend**2 * (3-2*blend)

    def solution(self, frame, target, bias):
        ref, c, d = self.ref, self.c, self.d
        w = self.weight(frame)
        if w == 0:
            return ref.pose[frame, 7:][self.arm]
        d.qpos[:7], d.qpos[c.qpos] = ref.pose[frame, :7], ref.pose[frame, 7:]
        d.qpos[c.qpos] = np.clip(d.qpos[c.qpos] + self.joint_correction, *c.soft_limits.T)
        matrix = self.rotation_correction @ ref.rotations[frame]
        mujoco.mju_mat2Quat(d.qpos[3:7], matrix.ravel())
        address = c.qpos[self.arm]
        desired = (1-w)*self.tips[frame] + w*(target + bias)
        for _ in range(7):
            tip = self.tip()
            mujoco.mj_comPos(c.model, d)
            mujoco.mj_jac(c.model, d, self.jac, None, tip, self.body)
            j = self.jac[:, c.qvel[self.arm]]
            delta = j.T @ np.linalg.solve(j@j.T + .003*np.eye(3), desired-tip)
            d.qpos[address] = np.clip(d.qpos[address] + np.clip(delta, -.22, .22), *c.soft_limits[self.arm].T)
        return d.qpos[address].copy()

    def goal(self, data, frame, observed, normal, *, align_first=False):
        ref, c = self.ref, self.c
        rot = rotation_z(np.arctan2(normal[1], normal[0]))
        self.joint_correction = data.qpos[c.qpos] - ref.pose[frame, 7:]
        self.rotation_correction = rot.T @ wall.rotation(data.qpos[3:7]) @ ref.rotations[frame].T
        # 预测参考窗口内的骨盆运动，并用本帧实测骨盆修正整个窗口。
        desired = ref.pose[frame, :3] + (observed - data.qpos[:3]) @ rot
        desired[0] += .020 - c.model.geom_size[self.hand, 0]
        # 接近键面时，以实际手端误差补偿动作跟踪误差。
        weight = self.weight(frame)
        if align_first or weight > .95:
            ax = data.geom_xmat[self.hand].reshape(3, 3)[:, 2]
            tip = data.geom_xpos[self.hand] + ax*np.sign(ax[:2]@normal)*c.model.geom_size[self.hand, 1]
            measured = ref.pose[frame, :3] + (tip - data.qpos[:3]) @ rot
            if align_first:
                # 横向或高度尚有偏差时在键面前留出空间，避免手沿墙面滑动。
                side_error = np.linalg.norm((desired-measured)[1:])
                clearance = .09 * np.clip((side_error-.02)/.04, 0., 1.)
                desired[0] -= clearance
            if weight > (.75 if align_first else .95):
                self.bias = np.clip(self.bias + .05*(desired-measured), -.075, .075)
        idx = np.minimum(frame+ref.offsets, len(ref.pose)-1)
        joints = ref.joints[idx].copy()
        for i, ix in enumerate(idx):
            q = self.solution(ix, desired, self.bias)
            joints[i, self.arm] = q
            if self.weight(ix) > 0:
                q1 = self.solution(min(ix+1, len(ref.pose)-1), desired, self.bias)
                joints[i, 29+self.arm] = np.clip((q1-q)/wall.DT, -8, 8)
        if self.start_joints is not None:
            # 用半秒多的连续参考连接实际停步姿态和示范首帧。
            phase = np.clip(idx / 30., 0., 1.)
            blend = phase**2 * (3 - 2*phase)
            rate = 6*phase*(1-phase) / (30*wall.DT)
            delta = self.start_joints - ref.joints[0, :29]
            joints[:, :29] += (1-blend[:, None])*delta
            joints[:, 29:] -= rate[:, None]*delta
        relative = (wall.rotation(data.qpos[3:7]).T @ rot @ ref.rotations[idx])[..., :2]
        return np.r_[joints.ravel(), relative.ravel()].astype(np.float32)


def ready_pose(c, refs, start):
    d = c.reset(refs["middle"])
    d.qpos[:2] = start
    mujoco.mj_forward(c.model, d)
    return d


@torch.inference_mode()
def episode_steps(c, rep, refs, decimation, lib, camera, label, start, instruction, output=None, *,
                  buttons=TARGETS, align_first=False):
    """每个控制周期给出真实状态和最近一次相机采样，结束时返回接触评测。"""
    from evaluation.reference_walk import CommandWalk, heading
    from PIL import Image, ImageDraw

    d = ready_pose(c, refs, start)
    driver = wall.MotionDriver(c, rep)
    initial = d.qpos[:2].copy()
    yaw0 = heading(wall.rotation(d.qpos[3:7]))
    walk = CommandWalk(c, lib, refs["middle"])
    reaches = [Reach(c, refs[k]) for k in TARGETS]
    rank = buttons.index(instruction)
    estimate = normal = press = stop = reach = None
    last_seen, quiet, heading_cmd = -100, 0, yaw0
    poses, readings, samples, phases, speeds = [d.qpos.copy()], [], [], [], []
    pad_ids = {c.model.geom(k).id: i for i, k in enumerate(buttons)}
    sliders = [c.model.joint(k).qposadr.item() for k in buttons]
    wall_id, hand = c.model.geom("wall").id, c.model.geom("robot/right_hand_collision").id
    name = f"{label}-{instruction}"
    reason = "行走超时"
    for t in range(max(1100, round((abs(start[0])/.13 + 12)/wall.DT))):
        if t % 5 == 0:
            rgb, objects = camera.read(d)
            chosen = None
            pixel = None
            if estimate is None and len(objects) == len(buttons):
                chosen = sorted(objects, key=lambda obs: obs[0][2])[rank]
            elif estimate is not None and objects:
                nearest = min(objects, key=lambda obs: np.linalg.norm(obs[0]-estimate))
                if np.linalg.norm(nearest[0]-estimate) < .08:
                    chosen = nearest
            if chosen is not None and (normal is not None or chosen[1] is not None):
                point, direction, pixel = chosen
                estimate = point if estimate is None else .7*estimate+.3*point
                normal = direction if normal is None else normal
                last_seen = t
                readings.append([t, *estimate])
                if output is not None and len(readings) == 1:
                    image = Image.fromarray(rgb)
                    draw = ImageDraw.Draw(image)
                    u, v = pixel
                    draw.ellipse((u-11,v-11,u+11,v+11), outline="lime", width=2)
                    image.save(output / f"{name}-camera.png")
        # 制动后低键可能离开视野。只在已定位的固定面板前短暂保留上次测量。
        memory_steps = 175 if stop is not None else 75
        if estimate is None or (press is None and t-last_seen > memory_steps):
            reason = "视觉目标丢失"
            break
        if press is None:
            lateral = np.array([-normal[1], normal[0]])
            reach = min(reaches, key=lambda r: abs(r.height-estimate[2]))
            waypoint = estimate[:2] - reach.stand_off*normal - reach.hand_y*lateral
            delta = waypoint-d.qpos[:2]
            ex, ey = delta@normal, delta@lateral
            stopping_distance = .035 + .20*max(0., d.qvel[:2]@normal)
            if stop is None and ex <= stopping_distance and abs(ey) <= .10:
                stop = t
            speed = 0. if stop is not None else float(np.clip(.95*ex, .08, .50))
            bearing = np.arctan2(normal[1], normal[0])
            if stop is None:
                bearing += np.clip(np.arctan2(ey, max(.22, ex)), -.65, .65)
            heading_cmd += np.clip(np.arctan2(np.sin(bearing-heading_cmd), np.cos(bearing-heading_cmd)), -.012, .012)
            goal = walk.goal(d, (speed, 0., 0.), heading_cmd-yaw0)
            quiet = quiet+1 if stop is not None and np.linalg.norm(d.qvel[:2]) < .12 else 0
            if quiet >= 25:
                if ex > .08:
                    stop, quiet = None, 0
                elif abs(ex) > .12 or abs(ey) > .15:
                    reason = "停步位置超出手臂操作范围"
                    break
                else:
                    press = t
                    reach.begin(d)
        if press is not None:
            frame = t - press
            if frame >= len(reach.ref.pose) and (max(speeds[-25:]) < .1 or frame >= len(reach.ref.pose)+75):
                reason = "动作结束"
                break
            goal = reach.goal(d, min(frame, len(reach.ref.pose)-1), estimate, normal,
                              align_first=align_first)
        stage = "按键" if press is not None else ("停步" if stop is not None else "行走")
        yield d, rgb, pixel, stage, TARGETS[reaches.index(reach)]
        action = driver.action(d, goal)
        d.ctrl[c.ctrl] = c.offset + c.scale*action
        for _ in range(decimation):
            mujoco.mj_step(c.model, d)
            mujoco.mj_forward(c.model, d)
            force, other, wall_force = wall.contact_forces(c.model, d, pad_ids, hand, wall_id)
            samples.append(np.r_[d.qpos[sliders], force, other, wall_force])
        poses.append(d.qpos.copy())
        phases.append(press is not None)
        speeds.append(np.linalg.norm(d.qvel[:2]))
        if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
            raise ValueError("物理状态异常")
        if d.qpos[2] < .20 or wall.rotation(d.qpos[3:7])[2, 2] < .5:
            reason = "跌倒"
            break

    p = np.asarray(poses)
    n = len(buttons)
    log = np.asarray(samples).reshape(-1, 3*n+1)
    active = np.repeat(phases, decimation).astype(bool)
    travel, force, other = log[:,:n], log[:,n:2*n], log[:,2*n:3*n]
    trigger_s, wrong, released = wall.score_button(travel, force, other, active, rank, c.model.opt.timestep, buttons)
    standing = len(speeds) >= 25 and max(speeds[-25:]) < .1 and p[-1,2] > .55
    # 键面真值只在回合结束后用于核对视觉误差。
    face = c.model.body_pos[c.model.body(instruction).id] - [wall.HALF_THICKNESS, 0, 0]
    errors = np.linalg.norm(np.asarray(readings).reshape(-1,4)[:,1:]-face, axis=1)
    if output is not None:
        np.savez_compressed(output / f"{name}.npz", qpos=p, press_phase=phases, planar_speed=speeds,
                            vision=readings, travel=travel, hand_force=force, other_force=other, wall_force=log[:,-1])
    return dict(trial=name, target=instruction, reason=reason, detections=len(readings),
                first_error_m=float(errors[0]) if len(errors) else None,
                initial_range_m=float(np.linalg.norm(face[:2]-initial)),
                forward_m=float((p[press if press is not None else -1, :2]-initial)@normal) if normal is not None else None,
                stop_s=None if stop is None else stop*wall.DT, switch_s=None if press is None else press*wall.DT,
                stop_xy=p[press,:2].tolist() if press is not None else None,
                reference_stand_off_m=reach.stand_off if reach is not None else None,
                end_xy=p[-1,:2].tolist(), target_xyz=face.tolist(),
                peak_mm=float(travel[:, rank].max()*1000) if len(log) else 0.,
                peak_hand_force_n=float(force[:,rank].max()) if len(log) else 0.,
                peak_wall_force_n=float(log[:,-1].max()) if len(log) else 0.,
                wrong=bool(wrong), trigger_s=trigger_s,
                released=released, standing=bool(standing), success=bool(released and standing and not wrong and reason=="动作结束"))


def episode(c, rep, refs, decimation, lib, camera, label, start, instruction, output):
    steps = episode_steps(c, rep, refs, decimation, lib, camera, label, start, instruction, output)
    while True:
        try:
            next(steps)
        except StopIteration as done:
            return done.value


def main():
    from deploy.play_official_comparison import RUN
    from evaluation.reference_walk import WalkingLibrary
    from training.p4_config import put_json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    rows, library = [], None
    for label, start, x, centers in SCENES:
        c, rep, refs, decimation = wall.setup(partial(scene, x=x, centers=centers))
        if library is None:
            library = WalkingLibrary(c, RUN / "data/motions.jsonl")
        with mujoco.Renderer(c.model, HEIGHT, WIDTH) as renderer:
            camera = ButtonCamera(renderer, c.model)
            for target in TARGETS:
                row = episode(c, rep, refs, decimation, library, camera, label, start, target, out)
                print(row, flush=True)
                rows.append(row)
                put_json(out / "results.json", dict(actor=str(wall.REPORTS/"actor-best.pt"), trials=rows))
                wall.record(c.model, out, row, wall_x=x)


if __name__ == "__main__":
    wall.use_official_sources()
    main()
