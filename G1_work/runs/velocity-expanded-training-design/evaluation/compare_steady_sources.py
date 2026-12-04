"""比较两次进入 0.30 米/秒恒速段后的背包 G1 姿态，直接读取部署模型回放。"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
import subprocess

import mujoco
import numpy as np
from PIL import Image, ImageDraw

import arms
from analyze_assets import heading
from render_detail import View, record


WINDOWS = {"由静止加到慢走": 175, "由行走降到慢走": 625}
NORMAL = arms.OUT.parents[2] / "data/normal-forward-walk"


def posture(model, q):
    geometry, feet, _ = arms.geometry(model, q)
    difference = feet[:, 0] - feet[:, 1]
    yaw = heading(q[:, 3:7])
    lead = difference[:, 0] * np.cos(yaw) + difference[:, 1] * np.sin(yaw)
    foot_phase = np.column_stack((lead, difference[:, 2]))
    data = mujoco.MjData(model)
    torso = model.body("robot/torso_link").id
    hands = [model.body(f"robot/{side}_wrist_yaw_link").id for side in ("left", "right")]
    rotations = []
    for pose in q:
        data.qpos[:] = pose
        mujoco.mj_fwdPosition(model, data)
        rotations.append(data.xmat[torso].reshape(3, 3).T @ data.xmat[hands].reshape(2, 3, 3))
    return foot_phase, np.array(rotations), geometry


def load_references(model, controller):
    refs = []
    for row in json.loads((NORMAL / "selection.json").read_text())["clips"]:
        if row["phase"] != "持续前行" or not 0.25 <= row["forward_m_s"] <= 0.40:
            continue
        with np.load(NORMAL / row["path"]) as raw:
            assert list(raw["joint_names"]) == controller.layout["joint_names"]
            q = np.zeros((len(raw["joint_pos"]), model.nq))
            q[:, :3], q[:, 3:7], q[:, controller.qpos] = raw["root_pos_w"], raw["root_quat_w"], raw["joint_pos"]
            yaw = heading(q[:, 3:7])
            v = raw["root_lin_vel_w"]
            speed = v[:, 0] * np.cos(yaw) + v[:, 1] * np.sin(yaw)
        phase, rotations, geometry = posture(model, q)
        refs.append(dict(clip=row["clip_id"], dataset=row["data_source"], q=q, speed=speed,
                         phase=phase, rotations=rotations, geometry=geometry))
    return refs


def opposite_swing(model, q):
    geometry, feet, _ = arms.geometry(model, q)
    yaw = heading(q[:, 3:7])
    feet = feet[:, :, :2] - q[:, None, :2]
    forward = feet[:, :, 0] * np.cos(yaw[:, None]) + feet[:, :, 1] * np.sin(yaw[:, None])
    pairs = ((geometry[:, 2], forward[:, 1]), (geometry[:, 7], forward[:, 0]))
    return [float(np.corrcoef(hand, ankle)[0, 1]) if min(hand.std(), ankle.std()) > 1e-6 else None
            for hand, ankle in pairs]


def measure(model, controller, data, refs):
    names = controller.layout["joint_names"]
    def joint_pair(name):
        return [controller.qpos[names.index(f"{side}_{name}_joint")] for side in ("left", "right")]

    wrists = joint_pair("wrist_roll")
    knees = joint_pair("knee")
    arm_ids = controller.qpos[[i for i, name in enumerate(names) if any(k in name for k in ("shoulder", "elbow", "wrist"))]]
    legacy = json.loads((arms.OUT / "steady-demo.json").read_text())
    legacy_ref = next(r for r in refs if r["clip"] == legacy["steady_source"])
    fixed = legacy["steady_start_frame_in_clip"]
    results = {}
    for case, start in WINDOWS.items():
        q = data["qpos"][start:start + 51]
        speed = float(data["velocity"][start:start + 50, 0].mean())
        assert len(q) == 51 and np.allclose(data["goal"][start:start + 50], [0.30, 0, 0])
        phase, hand, geometry = posture(model, q)
        force = data["force"][start:start + 50] > 1.0
        single = force.sum(1) == 1
        support_knee = np.rad2deg(q[1:, knees])[single[:, None] & force]
        matches = []
        for ref in refs:
            # 一秒实速接近时，按两踝前后差和高度差选步相。选帧只使用腿部信息。
            frames = np.arange(len(ref["q"]) - 50)[:, None] + np.arange(51)
            forward = ref["speed"][frames[:, :-1]].mean(1)
            valid = np.abs(forward - speed) <= 0.08
            if not valid.any():
                continue
            cost = ((ref["phase"][frames] - phase) ** 2).mean((1, 2))
            i = np.where(valid, cost, np.inf).argmin()
            ix = frames[i]
            trace = (hand * ref["rotations"][ix]).sum(axis=(-2, -1))
            hand_error = np.rad2deg(np.arccos(np.clip((trace - 1) / 2, -1, 1)))
            matches.append(dict(clip=ref["clip"], dataset=ref["dataset"], frame=int(i),
                                speed=float(forward[i]), foot_phase_rms_m=float(np.sqrt(cost[i])),
                                hand_error_deg=hand_error.mean(0).tolist(),
                                elbow_error_deg=float(np.abs(geometry[:, [0, 5]] - ref["geometry"][ix][:, [0, 5]]).mean()),
                                arms_rms_deg=float(np.sqrt(np.mean(np.rad2deg(q[:, arm_ids] - ref["q"][ix][:, arm_ids]) ** 2)))))
        arm_error = np.rad2deg(q[:, arm_ids] - legacy_ref["q"][fixed:fixed + 51, arm_ids])
        results[case] = dict(speed=speed, wrists_deg=np.rad2deg(q[:, wrists]).mean(0).tolist(),
                             elbows_deg=geometry[:, [0, 5]].mean(0).tolist(),
                             opposite_swing_correlation_2s=opposite_swing(model, data["qpos"][start-50:start+51]),
                             fixed_reference_arms_rms_deg=float(np.sqrt((arm_error ** 2).mean())),
                             slip_m_s=float(data["slip"][start:start + 50].mean()),
                             single_support_steps=int(single.sum()),
                             support_knee_deg=float(np.median(support_knee)) if len(support_knee) else None,
                             references=matches)
    return results


def source_report(checkpoints):
    packed = Path(arms.cfg["inputs"]["motion_file"])
    names = json.loads((packed/"motion_names.json").read_text())
    ends = np.load(packed/"motion_ends.npy")
    slow = defaultdict(list)
    for clip in json.loads((NORMAL/"selection.json").read_text())["clips"]:
        if clip["phase"] == "持续前行" and clip["forward_m_s"] < 0.40:
            source = clip["source_id"]
            if clip["data_source"] == "LAFAN1":
                source = "lafan1/g1/" + source
            lo, hi = (round(t*50) for t in clip["source_time_s"])
            slow[source].append((lo, hi, clip["data_source"]))
    result = {}
    for name, path in checkpoints.items():
        meta = json.loads((path/"metadata.json").read_text())
        matches = meta["external_motion_matches"]
        counts = Counter()
        for frame, count in matches["natural_used"].items():
            frame = int(frame)
            i = int(np.searchsorted(ends, frame, side="right"))
            recording, span = names[i].rsplit("@", 1)
            local = int(span.split("-")[0]) + frame - (int(ends[i-1]) if i else 0)
            for lo, hi, dataset in slow[recording]:
                if lo + 4 <= local and local + 77 < hi:
                    counts[dataset] += count
                    break
        result[name] = dict(slow_steady_clips_by_source=counts,
                            command_025_040=matches.get("steady_source_selection"),
                            natural_offered_by_phase=matches["natural_offered"],
                            natural_matched_by_phase=matches["natural_matched"])
    return result


def video(model, files, output):
    view = View(model)
    cell = (360, 322)
    header = 132
    canvas = (3 * cell[0], header + 2 * cell[1])
    wrist_joints = [int(model.joint(f"robot/{s}_wrist_roll_joint").qposadr[0]) for s in ("left", "right")]
    labels = ("共同起点 · 4 万轮", "原采样 · 2,000 轮", "新采样 · 2,000 轮")
    records = []
    for path in files:
        with np.load(path) as data:
            records.append({k: data[k] for k in ("qpos", "velocity", "goal")})
    movie = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                              "-s", f"{canvas[0]}x{canvas[1]}", "-r", "25", "-i", "-", "-an",
                              "-c:v", "libx264", "-preset", "fast", "-threads", "2", "-pix_fmt", "yuv420p",
                              "-movflags", "+faststart", str(output)], stdin=subprocess.PIPE)
    try:
        for name, start in WINDOWS.items():
            for i in range(start - 100, start + 50):
                im = Image.new("RGB", canvas, "#17252e")
                draw = ImageDraw.Draw(im)
                phase = "变速" if i < start - 50 else ("保持慢走" if i < start else "姿态统计区间")
                draw.text((12, 6), f"{name}    {phase}", font=record.font(24, True), fill="white")
                draw.text((canvas[0] - 12, 12), f"仿真 {i / 50:.2f} 秒   半速", anchor="rt",
                          font=record.font(17), fill="#b9cad4")
                for j, (label, row) in enumerate(zip(labels, records, strict=True)):
                    x = j * cell[0]
                    speed = row["velocity"][i-10:i, 0].mean()
                    goal = row["goal"][i-1, 0]
                    draw.text((x + 10, 49), label, font=record.font(21, True), fill="#ffcb8a")
                    draw.text((x + 10, 80), f"指令 {goal:.2f}   实速 {speed:.2f} 米/秒",
                              font=record.font(17), fill="white")
                    left, right = np.rad2deg(row["qpos"][i, wrist_joints])
                    draw.text((x + 10, 104), f"腕转角  左 {left:+.0f}°   右 {right:+.0f}°",
                              font=record.font(17), fill="white")
                    for side, front in enumerate((True, False)):
                        frame = view.frame(row["qpos"][i], front)
                        y = header + side * cell[1]
                        im.paste(frame.resize(cell), (x, y))
                        if j == 0:
                            draw.text((x + 10, y + 7), "正面" if front else "侧面",
                                      font=record.font(16), fill="white", stroke_width=1, stroke_fill="#17252e")
                movie.stdin.write(im.tobytes())
    finally:
        movie.stdin.close()
        status = movie.wait()
        view.renderer.close()
    if status:
        raise RuntimeError(f"录像生成结束码 {status}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    output = args.run / "evaluation"
    controls = {"parent": arms.parent, "original": next((arms.OUT.parent/"arms").glob("logs/*/*/checkpoints/step-002000"))}
    checkpoints = {p.name: p for p in sorted((args.run/"checkpoints").glob("step-*")) if (p/"metadata.json").is_file()}
    model, controller, _ = arms.gait.scene()
    refs = load_references(model, controller)
    measurements = {}
    paths = {}
    for name, checkpoint in (controls | checkpoints).items():
        folder = output/name
        folder.mkdir(exist_ok=True, parents=True)
        path = folder/(checkpoint.name+"-arms.npz")
        if not path.is_file():
            arms.main([checkpoint], folder)
        with np.load(path) as data:
            measurements[name] = measure(model, controller, data, refs)
        paths[name] = path
    (output/"两种慢走姿态.json").write_text(json.dumps(measurements, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    sources = source_report({"original": controls["original"], **checkpoints})
    (output/"示范实际选择.json").write_text(json.dumps(sources, ensure_ascii=False, indent=2) + "\n")
    if args.video:
        video(model, [paths[x] for x in ("parent", "original", "step-002000")], output/"两种慢走姿态.mp4")


if __name__ == "__main__":
    main()
