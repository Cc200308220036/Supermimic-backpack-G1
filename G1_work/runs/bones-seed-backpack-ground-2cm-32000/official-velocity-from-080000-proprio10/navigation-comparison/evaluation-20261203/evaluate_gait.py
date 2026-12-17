"""使用部署模型做原生物理回放，保存连续导航和留出片段的步态数据。"""
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator

from evaluate_controls import GROUPS, OUT, STANDING_POSE, checkpoints

EXPERIMENT = OUT.parents[1]
sys.path.insert(0, str(EXPERIMENT / "gait-comparison/four-speed-mujoco-20261202"))
from run_comparison import DT, scene
from deploy.run_motion import rotation
from evaluation.official_velocity_checkpoints import stop_delay

# 名称、持续时间、前进、侧移、转向。变速阶段线性过渡，恒速阶段单列。
PHASES = [
    ("站立", 1.5, 0, 0, 0), ("起步", 1, .30, 0, 0), ("慢走", 3, .30, 0, 0),
    ("加速", 1, .75, 0, 0), ("常速走", 4, .75, 0, 0),
    ("加速", 1, 1.25, 0, 0), ("快走", 3, 1.25, 0, 0),
    ("提速", 1, 2, 0, 0), ("高速直行", 4, 2, 0, 0),
    ("减速", 1.5, .75, 0, 0), ("恢复常速", 3, .75, 0, 0),
    ("开始转弯", .5, .75, 0, .65), ("向左转弯", 3, .75, 0, .65),
    ("停车", 4, 0, 0, 0),
]
LABELS = ("起始权重", *GROUPS)


def navigation():
    goals, phase = [], []
    previous = np.zeros(3)
    for i, (name, seconds, *target) in enumerate(PHASES):
        n = round(seconds / DT)
        ramp = name in {"起步", "加速", "提速", "减速", "开始转弯"}
        values = np.linspace(previous, target, n + 1)[1:] if ramp else np.tile(target, (n, 1))
        goals.extend(values)
        phase.extend([i] * n)
        previous = target
    return np.float32(goals), np.array(phase)


def load_start(model, c, arrays, i, moving):
    d = mujoco.MjData(model)
    d.qpos[:3], d.qpos[3:7] = arrays["root_pos_w"][i], arrays["root_quat_w"][i]
    d.qpos[c.qpos] = arrays["joint_pos"][i]
    if moving:
        d.qvel[:3] = arrays["root_lin_vel_w"][i]
        d.qvel[3:6] = rotation(d.qpos[3:7]).T @ arrays["root_ang_vel_w"][i]
        d.qvel[c.qvel] = arrays["joint_vel"][i]
    mujoco.mj_forward(model, d)
    return d


def contacts(model, d, c, feet, ground):
    force = np.zeros(2)
    tangential = np.zeros(2)
    wrench = np.empty(6)
    twists = np.empty((2, 6))
    for s, body in enumerate(c.feet):
        mujoco.mj_objectVelocity(model, d, mujoco.mjtObj.mjOBJ_XBODY, body, twists[s], 0)
    for i, hit in enumerate(d.contact):
        a, b = map(int, hit.geom)
        side = feet.get(b if a == ground else a)
        if ground not in (a, b) or side is None:
            continue
        mujoco.mj_contactForce(model, d, i, wrench)
        load = max(0., (hit.frame.reshape(3,3)[:,2] @ wrench[:3]) * (1 if a == ground else -1))
        arm = hit.pos - d.xpos[c.feet[side]]
        vel = twists[side, 3:] + np.cross(twists[side, :3], arm)
        force[side] += load
        tangential[side] += load * np.linalg.norm(vel[:2])
    return force, tangential.sum() / max(1., force.sum())


def run(model, c, feet, d, session, goals, *, command_filter=None, record_substeps=False):
    history = np.tile(c.sensor(d, rotation(d.qpos[3:7]), np.zeros(model.nu)), (10, 1))
    poses, twists, supports, slip, tilts = [d.qpos.copy()], [], [], [], []
    torso, ground = model.body("robot/torso_link").id, model.geom("terrain").id
    applied, fell = [], False
    substeps = [poses[0]] if record_substeps else None
    for goal in goals:
        if command_filter is not None:
            goal = command_filter(d, goal)
            applied.append(goal)
        features = [x.ravel() for x in np.split(history, [3,6,35,64], axis=1)]
        obs = np.concatenate([*features, goal]).astype(np.float32)[None]
        action = session.run(["actions"], {"obs": obs})[0][0]
        assert action.shape == (model.nu,) and np.isfinite(action).all()
        d.ctrl[c.ctrl] = c.offset + c.scale * action
        if substeps is None:
            mujoco.mj_step(model, d, nstep=4)
        else:
            for _ in range(4):
                mujoco.mj_step(model, d)
                substeps.append(d.qpos.copy())
        mujoco.mj_forward(model, d)
        rot = rotation(d.qpos[3:7])
        history[:-1] = history[1:]
        history[-1] = c.sensor(d, rot, action)
        heading = rot[:2, 0] / np.linalg.norm(rot[:2, 0])
        vx, vy = d.qvel[:2]
        twists.append([heading @ [vx,vy], heading @ [vy,-vx], (rot @ d.qvel[3:6])[2]])
        force, slide = contacts(model, d, c, feet, ground)
        supports.append(force)
        slip.append(slide)
        tilt = np.degrees(np.arccos(np.clip(d.xmat[torso,8], -1, 1)))
        tilts.append(tilt)
        poses.append(d.qpos.copy())
        if not np.isfinite(d.qpos).all() or d.qpos[2] < .48 or tilt > 45:
            fell = True
            break
    result = dict(qpos=np.array(poses), velocity=np.array(twists), force=np.array(supports),
                  slip=np.array(slip), tilt=np.array(tilts), fell=fell)
    if command_filter is not None:
        result["applied_commands"] = np.asarray(applied).reshape(-1, 3)
    if substeps is not None:
        result["substep_qpos"] = np.asarray(substeps)
    return result


def joint_pair(model, name):
    return [int(model.joint(f"robot/{side}_{name}_joint").qposadr[0]) for side in ("left","right")]


def joint_stats(model, q):
    knees, hips = [np.rad2deg(q[:, joint_pair(model, name)]) for name in ("knee","hip_pitch")]
    def excursion(values):
        return float(np.diff(np.percentile(values, [10,90], axis=0), axis=0).mean())
    return dict(knee_deg=float(np.median(knees)), knee_range_deg=excursion(knees), hip_range_deg=excursion(hips))


def nav_metrics(model, data, phases, goals):
    result = {}
    phases = phases[:len(data["velocity"])]
    for i in (2,4,6,8,10,12,13):
        idx = np.flatnonzero(phases == i)
        if not idx.size:
            continue
        ix = idx[-100:]
        vel, force = data["velocity"][ix], data["force"][ix] > 1
        q = data["qpos"][ix+1]
        knees = np.rad2deg(q[:, joint_pair(model,"knee")])
        contact = force.sum(1)
        single = (contact == 1)[:, None]
        row = dict(**joint_stats(model, q), forward=float(vel[:,0].mean()), yaw_rate=float(vel[:,2].mean()),
                   single_pct=float(100*np.mean(contact==1)), flight_pct=float(100*np.mean(contact==0)),
                   slip_m_s=float(data["slip"][ix].mean()), tilt_deg=float(data["tilt"][ix].mean()))
        for key, mask in (("stance_knee", single & force), ("swing_knee",single & ~force)):
            row[key] = float(np.median(knees[mask])) if mask.any() else None
        if i==13:
            v=data["velocity"][idx]
            stable=(data["force"][idx]>1).all(1)&(np.linalg.norm(v[:,:2],axis=1)<.05)&(abs(v[:,2])<.1)
            row["settled_s"]=stop_delay(stable) if len(stable)>=50 else None
            row["stop_distance_m"]=float(np.linalg.norm(np.diff(data["qpos"][idx[0]:idx[-1]+2,:2],axis=0),axis=1).sum())
        result[PHASES[i][0]]=row
    straight = np.where(phases < 11)[0]
    yaw = np.unwrap([np.arctan2(r[1,0],r[0,0]) for r in map(rotation,data["qpos"][:,3:7])])
    result["straight_heading_change_deg"] = float(np.degrees(yaw[straight[-1]+1]-yaw[0]))
    result["fell"] = data["fell"]
    return result


def equal_speed(model, controller, feet, stance, session):
    """从同一个站姿出发，挑出末两秒实速最接近 0.75 米/秒的一次。"""
    attempts=[]
    command=.75
    for _ in range(6):
        schedule=np.zeros((400,3),dtype=np.float32)
        schedule[75:150,0]=np.linspace(0,command,76)[1:]
        schedule[150:,0]=command
        d=load_start(model,controller,stance,0,False)
        trace=run(model,controller,feet,d,session,schedule)
        if trace["fell"]:
            raise RuntimeError("等速回放中途跌倒")
        real=float(trace["velocity"][-100:,0].mean())
        q=trace["qpos"][-100:]
        feet_down=trace["force"][-100:]>1
        one=(feet_down.sum(1)==1)[:,None]
        knees=np.rad2deg(q[:,joint_pair(model,"knee")])
        attempts.append(dict(command=command,real=real,**joint_stats(model,q),
                    stance_knee=float(np.median(knees[one & feet_down])),
                    swing_knee=float(np.median(knees[one & ~feet_down]))))
        if abs(real-.75)<.008:
            break
        command+=.75-real
    best=min(attempts,key=lambda row:abs(row["real"]-.75))
    return {"selected":best,"trials":attempts}


def main():
    model, controller, feet = scene()
    paths = checkpoints()
    sessions = {}
    for name in LABELS:
        path = paths[name if name == LABELS[0] else name+"/10000"] / "policy_velocity.onnx"
        graph = onnx.load(str(path))
        onnx.checker.check_model(graph)
        props = {p.key:p.value for p in graph.metadata_props}
        assert props["joint_names"].split(",") == controller.layout["joint_names"]
        assert props["velocity_coordinates"] == "heading_xy_world_yaw"
        sessions[name] = ReferenceEvaluator(graph)
    goals, phases = navigation()
    report = {"phases":PHASES, "dt":DT, "navigation":{}, "paired":[], "equal_speed":{}}
    saved = {}
    with np.load(STANDING_POSE) as stance:
        for name in LABELS:
            d = load_start(model,controller,stance,0,False)
            trace = run(model,controller,feet,d,sessions[name],goals)
            report["navigation"][name] = nav_metrics(model,trace,phases,goals)
            report["equal_speed"][name] = equal_speed(model,controller,feet,stance,sessions[name])
            if name in GROUPS:
                for k in ("qpos","velocity","force"):
                    saved[name+"_"+k]=trace[k]
    np.testing.assert_array_equal(saved[GROUPS[0]+"_qpos"][0], saved[GROUPS[1]+"_qpos"][0])
    packed = EXPERIMENT.parent / "official-velocity-distillation/packed"
    arr = {f.stem:np.load(f, mmap_mode="r") for f in packed.glob("*.npy")}
    assert json.loads((packed/"joint_names.json").read_text()) == controller.layout["joint_names"]
    sources = json.loads((EXPERIMENT/"evaluation/paired-gait-065000.json").read_text())["cases"]
    held = set(json.loads((EXPERIMENT/"gait-comparison/gait-targets.json").read_text())["excluded_sources"])
    assert {r["source"] for r in sources} == held
    names=json.loads((packed/"motion_names.json").read_text())
    for index, row in enumerate(sources):
        start = row["packed_start"]
        clip = np.searchsorted(arr["motion_ends"],start,side="right")
        lo = arr["motion_ends"][clip-1] if clip else 0
        hi = arr["motion_ends"][clip]
        assert names[clip].rsplit("@",1)[0] == row["source"] and start+100 <= hi
        idx = np.arange(start, start+100)
        sample=np.clip(idx[:,None]+np.arange(-12,13),lo,hi-1)
        quat=arr["root_quat_w"][sample]
        w,x,y,z=quat.transpose(2,0,1)
        yaw=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
        vx,vy=arr["root_lin_vel_w"][sample,:2].transpose(2,0,1)
        command=np.stack((np.cos(yaw)*vx+np.sin(yaw)*vy,-np.sin(yaw)*vx+np.cos(yaw)*vy,
                         arr["root_ang_vel_w"][sample,2]),axis=-1).mean(axis=1)
        ref=np.zeros((len(idx),model.nq))
        ref[:,:3], ref[:,3:7], ref[:,controller.qpos]=arr["root_pos_w"][idx],arr["root_quat_w"][idx],arr["joint_pos"][idx]
        pair={"source":row["source"],"start":start,"command_mean":command.mean(axis=0).tolist(),
              "reference":joint_stats(model,ref)}
        if index<3:
            saved[f"clip{index}_reference"]=ref
        for name in LABELS:
            d=load_start(model,controller,arr,start,True)
            trace=run(model,controller,feet,d,sessions[name],command)
            pair[name]=dict(**joint_stats(model,trace["qpos"][:-1]),fell=trace["fell"],
                            forward=float(trace["velocity"][:,0].mean()),slip_m_s=float(trace["slip"].mean()))
            if index<3 and name in GROUPS:
                saved[f"clip{index}_{name}"]=trace["qpos"][:-1]
        report["paired"].append(pair)
    np.savez_compressed(OUT/"replay.npz",goal=goals,phase=phases,**saved)
    (OUT/"gait.json").write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    print("完成连续导航及 12 段配对回放",flush=True)


if __name__=="__main__":
    main()
