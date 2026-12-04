"""按运动量遍历原始录制，并标出当前动作包可用范围。"""
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
EXPERIMENT = OUT.parent.parent
WORK = next(p for p in OUT.parents if p.name == "G1_work")
PACK = EXPERIMENT.parent / "official-velocity-distillation/packed"
SPEEDS = (0.15, 0.30, 0.50, 0.75)


def yaw_of(q):
    w, x, y, z = q.T
    return np.unwrap(np.arctan2(2 * (w*z+x*y), 1-2*(y*y+z*z)))


def mean_windows(a, starts, length):
    c = np.concatenate((np.zeros((1, a.shape[1])), np.cumsum(a, axis=0, dtype=np.float64)))
    return (c[starts+length]-c[starts])/length


def name_flags(source):
    name = Path(source).name.lower()
    return [word for word in (
        "injured", "sick", "weak", "drunk", "zombie", "amateur", "angry",
        "sad", "happy", "sexy", "sneak", "crouch", "hands_on_back", "shoulder_amplified",
        "carry", "crate", "hold", "two_hands", "one_hand", "push", "pull",
        "object", "heavy", "light", "dance", "backward", "sideways", "arc", "circle",
        "start", "stop", "transition", "turn", "stair", "slope"
    ) if word in name]


def main():
    rows = [json.loads(s) for s in (EXPERIMENT.parent/"data/motions.jsonl").read_text().splitlines()]
    originals = {r["clip_id"]: r for r in rows if not r["is_mirror"]}
    excluded = set(json.loads((EXPERIMENT/"gait-comparison/gait-targets.json").read_text())["excluded_sources"])
    packed = defaultdict(list)
    ends = np.load(PACK/"motion_ends.npy")
    names = json.loads((PACK/"motion_names.json").read_text())
    for i, name in enumerate(names):
        source, span = name.rsplit("@", 1)
        if "_M.csv" in source:
            continue
        lo, hi = map(int, span.split("-"))
        packed[source].append(dict(source_start=lo, source_end=hi, packed_start=int(ends[i-1]) if i else 0, packed_end=int(ends[i])))
    output, errors = [], []
    source_stats = []
    for number, (source, row) in enumerate(originals.items(), 1):
        path = WORK/row["path"]
        try:
            with np.load(path) as z:
                quat = z["root_quat_w"]
                lin = z["root_lin_vel_w"]
                ang = z["root_ang_vel_w"]
                pos = z["root_pos_w"]
                fps = float(z["fps"])
            if fps != 50 or not np.isfinite(lin).all() or not np.isfinite(quat).all():
                raise ValueError("帧率或数值检查失败")
        except (OSError, ValueError, KeyError) as exc:
            errors.append(dict(source=source, error=str(exc)))
            continue
        yaw = yaw_of(quat)
        twist = np.column_stack((np.cos(yaw)*lin[:, 0]+np.sin(yaw)*lin[:, 1],
                                 -np.sin(yaw)*lin[:, 0]+np.cos(yaw)*lin[:, 1], ang[:, 2]))
        if "slow" in source or source in packed:
            source_stats.append(dict(source=source, category=row["category"], in_pack=source in packed,
                                     duration_s=len(pos)/50, vx_percentiles=np.percentile(twist[:, 0], [10, 50, 90]).tolist()))
        for length in (100, 50):
            starts = np.arange(4, len(lin)-length-4, 5)
            if not len(starts):
                continue
            avg = mean_windows(twist, starts, length)
            half1 = mean_windows(twist, starts, length//2)[:, 0]
            half2 = mean_windows(twist, starts+length//2, length//2)[:, 0]
            delta_yaw = yaw[starts+length]-yaw[starts]
            common = (abs(avg[:, 1]) <= 0.05) & (abs(avg[:, 2]) <= 0.1) & (abs(delta_yaw) <= np.deg2rad(12))
            for speed in SPEEDS:
                tolerance = max(0.05, 0.2*speed)
                half_tolerance = max(0.08, 0.25*speed)
                ok = common & (abs(avg[:, 0]-speed) <= tolerance)
                ok &= (abs(half1-speed) <= half_tolerance) & (abs(half2-speed) <= half_tolerance)
                ids = np.flatnonzero(ok)
                if not len(ids):
                    continue
                groups = np.split(ids, np.flatnonzero(np.diff(ids)>1)+1)
                def quality(group):
                    return (len(group), -float(np.mean(abs(avg[group, 0]-speed))))
                group = max(groups, key=quality)
                best = group[np.argmin(abs(avg[group, 0]-speed))]
                start, end = int(starts[best]), int(starts[best]+length)
                # A qualifying window can be used for a 32-step rollout plus 45 future frames.
                containers = [x for x in packed[source] if x["source_start"]+4 <= start and start+77 < x["source_end"]]
                displacement = pos[end, :2]-pos[start, :2]
                displacement_body = np.array([[np.cos(yaw[start]), np.sin(yaw[start])],
                                               [-np.sin(yaw[start]), np.cos(yaw[start])]]) @ displacement
                output.append(dict(source=source, path=row["path"], category=row["category"],
                    actor=row["actor_uid"], holdout=source in excluded, flags=name_flags(source),
                    target_speed=speed, window_s=length/50, windows=int(len(ids)),
                    longest_start_range=[int(starts[group[0]]), int(starts[group[-1]])],
                    longest_span_s=float((starts[group[-1]]-starts[group[0]]+length)/50),
                    frame_range=[start, end], mean_velocity=avg[best].tolist(),
                    half_forward_means=[float(half1[best]), float(half2[best])],
                    net_yaw_deg=float(np.degrees(delta_yaw[best])),
                    yaw_range_deg=float(np.degrees(np.ptp(yaw[start:end+1]))),
                    displacement_body_m=displacement_body.tolist(),
                    packed_ranges=packed[source], selected_window_training_compatible=bool(containers),
                    selected_packed_start=containers[0]["packed_start"]+start-containers[0]["source_start"] if containers else None))
        if number % 5000 == 0:
            print(f"已核对 {number}/{len(originals)} 段原始录制，候选条目 {len(output)}", flush=True)
    report = dict(original_recordings=len(originals), packed_original_recordings=sum(bool(x) for x in packed.values()),
                  inspected=len(originals)-len(errors), errors=errors, criteria=dict(speeds=SPEEDS, windows_s=[2, 1],
                  mean_forward_tolerance="max(0.05,0.20*speed)", half_forward_tolerance="max(0.08,0.25*speed)",
                  mean_lateral_limit=0.05, mean_yaw_rate_limit=0.1, net_yaw_limit_deg=12, frame_stride=5,
                  meanings="两秒用于持续慢走初筛；一秒用于定位短段及起停。名称标记仅供人工核对，扫描覆盖全部类别。"), candidates=output)
    (OUT/"library-scan.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n")
    (OUT/"source-speeds.json").write_text(json.dumps(source_stats, ensure_ascii=False, indent=2)+"\n")
    print("完成", report["inspected"], "读取问题", len(errors), flush=True)
    for length in (2, 1):
        for speed in SPEEDS:
            rr=[r for r in output if r["window_s"]==length and r["target_speed"]==speed]
            print(length, speed, "录制", len(rr), "中性类别", sum(r["category"]=="Basic Locomotion Neutral" for r in rr),
                  "类别数", dict(Counter(r["category"] for r in rr)), flush=True)


if __name__ == "__main__":
    main()
