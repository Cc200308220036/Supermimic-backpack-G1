"""已有录像与示范的逐帧分析；所有输出写入本目录。"""
import json
from pathlib import Path
import sys

import numpy as np

OUT = Path(__file__).resolve().parent
EXPERIMENT = OUT.parent
WORK = next(p for p in OUT.parents if p.name == "G1_work")
PACK = EXPERIMENT.parent / "official-velocity-distillation/packed"
sys.path[:0] = [str(WORK), str(EXPERIMENT / "navigation-mixed-50000/evaluation-20261203")]
import evaluate_posture
import evaluate_gait as gait


def write(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def heading(q):
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.arctan2(2 * (w*z+x*y), 1-2*(y*y+z*z))


def references():
    arrays = {f.stem: np.load(f, mmap_mode="r") for f in PACK.glob("*.npy")}
    names = json.loads((PACK / "motion_names.json").read_text())
    joints = json.loads((PACK / "joint_names.json").read_text())
    manifest = [json.loads(line) for line in (EXPERIMENT.parent / "data/motions.jsonl").open()]
    allowed = {r["clip_id"] for r in manifest if r["category"] == "Basic Locomotion Neutral"}
    raw = np.load(EXPERIMENT / "navigation-heading-10000/evaluation/step-010000-replay.npz")
    candidates, clip_ids = [], []
    for i, (name, hi) in enumerate(zip(names, arrays["motion_ends"], strict=True)):
        if name.rsplit("@", 1)[0] not in allowed or "_M.csv" in name:
            continue
        lo = int(arrays["motion_ends"][i-1]) if i else 0
        frames = np.arange(lo+15, hi-60, 5)
        candidates.extend(frames.tolist())
        clip_ids.extend([i]*len(frames))
    frames = np.array(candidates)
    ids = np.array(clip_ids)
    offsets = np.arange(-4, 5)
    twist = []
    for dt in [-10, 0, 10, 20, 30, 40, 50]:
        ix = frames[:, None] + dt + offsets
        yaw = heading(arrays["root_quat_w"][ix])
        lin = arrays["root_lin_vel_w"][ix]
        twist.append(np.stack((np.cos(yaw)*lin[...,0]+np.sin(yaw)*lin[...,1],
                               -np.sin(yaw)*lin[...,0]+np.cos(yaw)*lin[...,1],
                               arrays["root_ang_vel_w"][ix,2]), axis=-1).mean(1))
    twist = np.stack(twist, axis=1)
    output, samples = [], {}
    for label, start in [("standing_start", 75), ("walking_acceleration", 275)]:
        target = np.stack([raw["velocity"][start+dt-4:start+dt+5].mean(0) for dt in [-10,0,10,20,30,40,50]])
        valid = (abs(twist[:,:,1]).max(1) < .15) & (abs(twist[:,:,2]).max(1) < .30)
        if label == "standing_start":
            valid &= (np.abs(twist[:,:2,0]).max(1)<.07) & (twist[:,-1,0]>.20)
        else:
            valid &= (twist[:,1,0]>.20) & (twist[:,1,0]<.45) & (twist[:,-1,0]>.6)
        score = ((twist[:,:,0]-target[:,0])**2).mean(1) + .25*(twist[:,:,1:]**2).mean((1,2))
        score[~valid] = np.inf
        clean = np.array([any(s in names[i] for s in ("walk_forward", "jog_forward", "run_forward", "neutral_walk")) for i in ids])
        nearest = int(np.argmin(score))
        print(label, "仅按运动量最接近", names[ids[nearest]], float(score[nearest]), flush=True)
        score[~clean] = np.inf
        best = np.argsort(score)[:min(3, int(np.isfinite(score).sum()))]
        assert len(best) > 0
        for rank, j in enumerate(best):
            assert np.isfinite(score[j])
            f = frames[j]
            key = f"{label}_{rank}"
            samples[key+"_qpos"] = np.concatenate((arrays["root_pos_w"][f:f+51], arrays["root_quat_w"][f:f+51], arrays["joint_pos"][f:f+51]),axis=1)
            samples[key+"_velocity"] = twist[j]
            output.append(dict(case=label, rank=rank, packed_start=int(f), name=names[ids[j]],
                               source=names[ids[j]].rsplit("@",1)[0], valid_candidates=int(valid.sum()),
                               clean_candidates=int(np.isfinite(score).sum()),
                               kinematic_nearest_name=names[ids[nearest]],
                               sampled_time_s=[-.2,0,.2,.4,.6,.8,1], reference_twist=twist[j].tolist(),
                               measured_twist=target.tolist(), speed_rmse=float(np.sqrt(((twist[j,:,0]-target[:,0])**2).mean()))))
    np.savez_compressed(OUT / "matched-demonstrations.npz", **samples)
    write("matched-demonstrations.json", output)
    reset_index = [json.loads(line) for line in (EXPERIMENT / "velocity-reference.jsonl").open()]
    f = np.array([(int(arrays["motion_ends"][r["index"]-1]) if r["index"] else 0) + r["start"] for r in reset_index])
    speed = np.linalg.norm(arrays["root_lin_vel_w"][f,:2],axis=1)
    arm = [i for i,n in enumerate(joints) if any(k in n for k in ("shoulder","elbow","wrist"))]
    with np.load(gait.STANDING_POSE) as stance:
        stance_arm = stance["joint_pos"][0,arm]
        distance = np.sqrt(((arrays["joint_pos"][f][:,arm]-stance_arm)**2).mean(1))
        write("reset-distribution.json", dict(windows=len(f), speed_percentiles=np.percentile(speed,[10,50,90]).tolist(),
            stationary_fraction=float((speed<.05).mean()),
            stationary_and_arm_rms_under_10deg_fraction=float(((speed<.05)&(distance<np.deg2rad(10))).mean()),
            arm_rms_deg_percentiles=np.rad2deg(np.percentile(distance,[10,50,90])).tolist(),
            arm_joint_names=[joints[i] for i in arm], stance_arm_deg=np.rad2deg(stance_arm).tolist(),
            stance_height=float(stance["root_pos_w"][0,2]),
            reference_arm_deg_percentiles=np.rad2deg(np.percentile(arrays["joint_pos"][f][:,arm],[10,50,90],axis=0)).tolist()))
    print("示范匹配完成", output[0]["speed_rmse"], output[3]["speed_rmse"], flush=True)


if __name__ == "__main__":
    references()
