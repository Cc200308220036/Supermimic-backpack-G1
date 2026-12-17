"""从 59,806 段动作库中精选干净、自然垂臂、左右镜像成对的侧走（SIDE）与倒走（REVERSE）教师池。"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

DATA_DIR = Path("/home/jeir/cyw/SuperMimic_ws/G1_work/runs/velocity-fullspeed-v2-20261210/data/motions")
PACKED = DATA_DIR / "packed"
EXCL_PATH = Path(
    "/home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-seed-backpack-ground-2cm-32000/"
    "official-velocity-from-080000-proprio10/gait-comparison/gait-targets.json"
)
ADDED_EXCL = {
    "lafan1/g1/walk2_subject1.csv",
    "lafan1/g1/walk2_subject3.csv",
    "lafan1/g1/walk2_subject4.csv",
}
OUT_PATH = Path(__file__).resolve().parent / "omni_teacher_pool.json"


def base_rec(src: str) -> str:
    return re.sub(r"_M(?=\.csv$)", "", src)


def mirror_name(name: str) -> str | None:
    src, span = name.rsplit("@", 1)
    if src.endswith("_M.csv"):
        return src[:-6] + ".csv@" + span
    if src.endswith(".csv"):
        return src[:-4] + "_M.csv@" + span
    return None


def main() -> None:
    names = json.loads((PACKED / "motion_names.json").read_text())
    name_to_idx = {n: i for i, n in enumerate(names)}
    ends = np.load(PACKED / "motion_ends.npy")
    starts = np.r_[0, ends[:-1]]
    jnames = json.loads((PACKED / "joint_names.json").read_text())
    pos = np.load(PACKED / "root_pos_w.npy", mmap_mode="r")
    quat = np.load(PACKED / "root_quat_w.npy", mmap_mode="r")
    vel = np.load(PACKED / "root_lin_vel_w.npy", mmap_mode="r")
    ang = np.load(PACKED / "root_ang_vel_w.npy", mmap_mode="r")
    jpos = np.load(PACKED / "joint_pos.npy", mmap_mode="r")

    excluded = set(json.loads(EXCL_PATH.read_text())["excluded_sources"]) | ADDED_EXCL
    allowed = set()
    with (DATA_DIR / "external-motion-manifest.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            if r["category"] in {"Basic Locomotion Neutral", "Baseline"}:
                allowed.add(r["clip_id"])

    l_shp, r_shp = jnames.index("left_shoulder_pitch_joint"), jnames.index("right_shoulder_pitch_joint")
    l_shr, r_shr = jnames.index("left_shoulder_roll_joint"), jnames.index("right_shoulder_roll_joint")
    l_elb, r_elb = jnames.index("left_elbow_joint"), jnames.index("right_elbow_joint")
    l_wr, r_wr = jnames.index("left_wrist_roll_joint"), jnames.index("right_wrist_roll_joint")

    side_bins = [
        ("side_0.22_0.45", 0.22, 0.45, 8),
        ("side_0.45_0.70", 0.45, 0.70, 5),
        ("side_0.70_1.15", 0.70, 1.15, 5),
    ]
    rev_bins = [
        ("rev_0.22_0.45", 0.22, 0.45, 6),
        ("rev_0.45_0.75", 0.45, 0.75, 4),
        ("rev_0.75_1.15", 0.75, 1.15, 4),
    ]
    cands = defaultdict(list)
    seen = set()

    for i, name in enumerate(names):
        if "@" not in name or not name.startswith("g1/"):
            continue
        src, span = name.rsplit("@", 1)
        if src.endswith("_M.csv"):
            continue
        mname = mirror_name(name)
        if mname is None or mname not in name_to_idx:
            continue
        msrc = mname.rsplit("@", 1)[0]
        if base_rec(src) in excluded or src not in allowed or msrc not in allowed:
            continue
        if (name, mname) in seen:
            continue
        seen.add((name, mname))

        j = name_to_idx[mname]
        lo, hi = int(starts[i]), int(ends[i])
        n_clip = hi - lo
        if n_clip < 110 or (int(ends[j]) - int(starts[j])) != n_clip:
            continue

        q = np.array(quat[lo:hi])
        w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        v = np.array(vel[lo:hi])
        vx = v[:, 0] * np.cos(yaw) + v[:, 1] * np.sin(yaw)
        vy = -v[:, 0] * np.sin(yaw) + v[:, 1] * np.cos(yaw)
        wz = np.array(ang[lo:hi, 2])
        pz = np.array(pos[lo:hi, 2])
        jp = np.array(jpos[lo:hi])

        mvx, mvy, mwz = float(vx.mean()), float(vy.mean()), float(wz.mean())
        dyaw = float(np.degrees(np.ptp(np.unwrap(yaw))))
        if float(pz.mean()) < 0.72 or float(pz.min()) < 0.68 or abs(mwz) > 0.15 or dyaw > 22.0:
            continue

        shp90 = float(np.percentile(np.maximum(np.abs(np.degrees(jp[:, l_shp])), np.abs(np.degrees(jp[:, r_shp]))), 90))
        shr90 = float(np.percentile(np.maximum(np.degrees(jp[:, l_shr]), -np.degrees(jp[:, r_shr])), 90))
        wr90 = float(np.percentile(np.maximum(np.abs(np.degrees(jp[:, l_wr])), np.abs(np.degrees(jp[:, r_wr]))), 90))
        elb_med = float(np.median(0.5 * (np.degrees(jp[:, l_elb]) + np.degrees(jp[:, r_elb]))))
        shp_lim = 36.0 if abs(mvy) >= 0.70 else 28.0
        if shp90 > shp_lim or shr90 > 28.0 or wr90 > 40.0 or elb_med < -45.0 or elb_med > 68.0:
            continue

        item = dict(
            idx=i, midx=j, name=name, mname=mname, src=src, msrc=msrc, frames=n_clip,
            vx=round(mvx, 3), vy=round(mvy, 3), pz=round(float(pz.mean()), 3),
            shp90=round(shp90, 1), shr90=round(shr90, 1), wr90=round(wr90, 1),
            elb=round(elb_med, 1), dyaw=round(dyaw, 1),
        )
        # Pure side-stepping
        if abs(mvx) <= 0.12:
            spd = abs(mvy)
            for bname, blo, bhi, _ in side_bins:
                if blo <= spd < bhi:
                    cands[bname].append(item)
                    break
        # Pure reverse walking
        elif mvx < 0 and abs(mvy) <= 0.10:
            spd = abs(mvx)
            for bname, blo, bhi, _ in rev_bins:
                if blo <= spd < bhi:
                    cands[bname].append(item)
                    break

    selected = []
    summary = {}
    used_src = set()
    for bname, blo, bhi, want in side_bins + rev_bins:
        arr = cands[bname]
        # Prefer low shoulder pitch (arms relaxed down), upright pelvis, low yaw drift, natural elbow
        arr.sort(key=lambda c: c["shp90"] + 0.5 * c["shr90"] + 0.3 * c["dyaw"] - 25.0 * (c["pz"] - 0.75))
        chosen = []
        subj_cnt = defaultdict(int)
        for c in arr:
            if len(chosen) >= want:
                break
            if c["src"] in used_src:
                continue
            subj = c["src"].split("__")[-1].replace(".csv", "")
            if subj_cnt[subj] >= 2 and len(arr) > want * 2:
                continue
            chosen.append(c)
            used_src.add(c["src"])
            subj_cnt[subj] += 1
        for c in chosen:
            selected.append(dict(kind="side" if bname.startswith("side") else "reverse", bin=bname,
                                 clip_name=c["name"], source_id=c["src"], mirrored=False,
                                 vx=c["vx"], vy=c["vy"], pz=c["pz"], shp90=c["shp90"], shr90=c["shr90"], elb=c["elb"]))
            selected.append(dict(kind="side" if bname.startswith("side") else "reverse", bin=bname,
                                 clip_name=c["mname"], source_id=c["msrc"], mirrored=True,
                                 vx=c["vx"], vy=-c["vy"], pz=c["pz"], shp90=c["shp90"], shr90=c["shr90"], elb=c["elb"]))
        summary[bname] = dict(
            candidates=len(arr),
            selected_pairs=len(chosen),
            selected_clips=2 * len(chosen),
            shp90_mean=round(float(np.mean([x["shp90"] for x in chosen])), 1) if chosen else None,
            pz_mean=round(float(np.mean([x["pz"] for x in chosen])), 3) if chosen else None,
        )
        print(f"  [{bname}] {summary[bname]}")

    out = dict(summary=summary, total_clips=len(selected), clips=selected)
    OUT_PATH.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] 保存 {len(selected)} 段全向自然示范到 {OUT_PATH}")


if __name__ == "__main__":
    main()
