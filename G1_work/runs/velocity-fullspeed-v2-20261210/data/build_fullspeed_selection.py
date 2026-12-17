"""阶段 0：在已清洗动作库基础上，经 MuJoCo 全几何审计筛选 0.55~2.20 m/s 镜像成对直立走/跑自然区间。"""
import json
import os
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import mujoco
import numpy as np

sys.path.insert(0, "/home/jeir/cyw/SuperMimic_ws/G1_work/runs/velocity-expanded-training-design/palm-comparison")
sys.path.insert(0, "/home/jeir/cyw/SuperMimic_ws/G1_work/runs/velocity-expanded-training-design/slow-walk-finetune")

from evaluate import Geometry, gait, heading  # noqa: E402

SRC_DATA = Path("/home/jeir/cyw/SuperMimic_ws/G1_work/runs/velocity-from-scratch-20261206/velocity-clean-gait-data/motions")
OUT_DIR = Path("/home/jeir/cyw/SuperMimic_ws/G1_work/runs/velocity-fullspeed-v2-20261210/data")
OUT_MOTIONS = OUT_DIR / "motions"
EXCL_PATH = Path("/home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-seed-backpack-ground-2cm-32000/official-velocity-from-080000-proprio10/gait-comparison/gait-targets.json")
ADDED_EXCL = {
    "lafan1/g1/walk2_subject1.csv",
    "lafan1/g1/walk2_subject3.csv",
    "lafan1/g1/walk2_subject4.csv",
}

BINS = [
    ("0.68_0.88", 0.68, 0.88, 6),  # fills 0.75 m/s & bridges cleanly with existing 0.564 m/s
    ("0.88_1.15", 0.88, 1.15, 5),
    ("1.15_1.50", 1.15, 1.50, 5),
    ("1.50_2.20", 1.50, 2.20, 6),
]


def base_recording(source_id: str) -> str:
    return re.sub(r"_M(?=\.csv$)", "", source_id)


def mirror_name(name: str) -> str | None:
    src, span = name.rsplit("@", 1)
    if src.endswith("_M.csv"):
        return src[:-6] + ".csv@" + span
    if src.endswith(".csv"):
        return src[:-4] + "_M.csv@" + span
    return None


def main():
    OUT_MOTIONS.mkdir(parents=True, exist_ok=True)
    # 1. Symlink packed (saves ~3 GB disk space) and copy reference/manifest
    packed_dst = OUT_MOTIONS / "packed"
    if packed_dst.is_symlink() or packed_dst.exists():
        if packed_dst.is_symlink():
            packed_dst.unlink()
        else:
            raise RuntimeError(f"Refusing to overwrite non-symlink {packed_dst}")
    packed_dst.symlink_to(SRC_DATA / "packed")
    shutil.copyfile(SRC_DATA / "velocity-reference.jsonl", OUT_MOTIONS / "velocity-reference.jsonl")
    shutil.copyfile(SRC_DATA / "external-motion-manifest.jsonl", OUT_MOTIONS / "external-motion-manifest.jsonl")

    # 2. Load packed arrays & manifest
    packed = SRC_DATA / "packed"
    names = json.loads((packed / "motion_names.json").read_text())
    name_to_idx = {n: i for i, n in enumerate(names)}
    ends = np.load(packed / "motion_ends.npy")
    starts = np.r_[0, ends[:-1]]
    jnames = json.loads((packed / "joint_names.json").read_text())
    pos = np.load(packed / "root_pos_w.npy", mmap_mode="r")
    quat = np.load(packed / "root_quat_w.npy", mmap_mode="r")
    vel = np.load(packed / "root_lin_vel_w.npy", mmap_mode="r")
    ang = np.load(packed / "root_ang_vel_w.npy", mmap_mode="r")
    jpos = np.load(packed / "joint_pos.npy", mmap_mode="r")

    excluded = set(json.loads(EXCL_PATH.read_text())["excluded_sources"]) | ADDED_EXCL
    manifest_allowed = set()
    with (SRC_DATA / "external-motion-manifest.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            if r["category"] in {"Basic Locomotion Neutral", "Baseline"}:
                manifest_allowed.add(r["clip_id"])

    orig_sel = json.loads((SRC_DATA / "selection.json").read_text())
    existing_sources = set()
    for c in orig_sel["clips"]:
        s = c["source_id"]
        if c["data_source"] == "LAFAN1":
            s = "lafan1/g1/" + s
        existing_sources.add(s)

    l_hy, r_hy = jnames.index("left_hip_yaw_joint"), jnames.index("right_hip_yaw_joint")
    l_kn, r_kn = jnames.index("left_knee_joint"), jnames.index("right_knee_joint")
    l_shy, r_shy = jnames.index("left_shoulder_yaw_joint"), jnames.index("right_shoulder_yaw_joint")
    l_elb, r_elb = jnames.index("left_elbow_joint"), jnames.index("right_elbow_joint")

    # 3. Fast pre-filter for mirror-paired straight upright clips
    pre_candidates = defaultdict(list)
    seen_pairs = set()
    for i, name in enumerate(names):
        if "@" not in name or not name.startswith("g1/"):
            continue
        src, span = name.rsplit("@", 1)
        if src.endswith("_M.csv"):
            continue  # process from original side and pair with _M
        mname = mirror_name(name)
        if mname is None or mname not in name_to_idx:
            continue
        msrc = mname.rsplit("@", 1)[0]
        if base_recording(src) in excluded:
            continue
        if src not in manifest_allowed or msrc not in manifest_allowed:
            continue
        if src in existing_sources or msrc in existing_sources:
            continue
        if (name, mname) in seen_pairs:
            continue
        seen_pairs.add((name, mname))

        j = name_to_idx[mname]
        lo_clip, hi_clip = int(starts[i]), int(ends[i])
        n_clip = hi_clip - lo_clip
        if n_clip < 110 or (int(ends[j]) - int(starts[j])) != n_clip:
            continue
        clip_first, clip_last = map(int, span.split("-"))

        # Check full clip if <= 220 frames, AND sliding 150-frame steady windows (captures 0.70~0.88 steady segments!)
        if n_clip <= 220:
            sub_ranges = [(0, n_clip)]
            if n_clip >= 165:
                sub_ranges.extend([(s0, s0 + 150) for s0 in range(15, n_clip - 150 + 1, 30)])
        else:
            sub_ranges = [(s0, s0 + 150) for s0 in range(0, n_clip - 150 + 1, 30)]

        q_all = np.array(quat[lo_clip:hi_clip])
        w, x, y, z = q_all[:, 0], q_all[:, 1], q_all[:, 2], q_all[:, 3]
        yaw_all = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        v_all = np.array(vel[lo_clip:hi_clip])
        vx_all = v_all[:, 0] * np.cos(yaw_all) + v_all[:, 1] * np.sin(yaw_all)
        vy_all = -v_all[:, 0] * np.sin(yaw_all) + v_all[:, 1] * np.cos(yaw_all)
        wz_all = np.array(ang[lo_clip:hi_clip, 2])
        pz_all = np.array(pos[lo_clip:hi_clip, 2])
        jp_all = np.array(jpos[lo_clip:hi_clip])

        added_this_clip = False
        for s0, s1 in sub_ranges:
            vx = vx_all[s0:s1]
            mvx = float(vx.mean())
            if mvx < 0.68 or mvx >= 2.20:
                continue
            if (s0 > 0 or s1 < n_clip) and mvx >= 0.90:
                continue
            win = s1 - s0
            h1, h2 = float(vx[: win // 2].mean()), float(vx[win // 2 :].mean())
            if max(abs(h1 - mvx), abs(h2 - mvx)) > 0.16 * mvx:
                continue
            vy = vy_all[s0:s1]
            wz = wz_all[s0:s1]
            yaw = yaw_all[s0:s1]
            if abs(float(vy.mean())) > 0.045 or abs(float(wz.mean())) > 0.09:
                continue
            if float(np.degrees(np.ptp(np.unwrap(yaw)))) > 16.0:
                continue
            if float(vx.std()) > 0.24 * mvx + 0.05:
                continue
            pz = pz_all[s0:s1]
            if float(pz.min()) < 0.705 or float(pz.mean()) < 0.735:
                continue
            jp = jp_all[s0:s1]
            hy_max = float(np.median(np.maximum(np.abs(np.degrees(jp[:, l_hy])), np.abs(np.degrees(jp[:, r_hy])))))
            shy_max = float(np.median(np.maximum(np.abs(np.degrees(jp[:, l_shy])), np.abs(np.degrees(jp[:, r_shy])))))
            kn_min = float(np.percentile(np.minimum(np.degrees(jp[:, l_kn]), np.degrees(jp[:, r_kn])), 10))
            elb_med = float(np.median(0.5 * (np.degrees(jp[:, l_elb]) + np.degrees(jp[:, r_elb]))))
            shy_lim = 29.0 if mvx < 0.90 else 25.0
            if hy_max > 17.5 or shy_max > shy_lim or kn_min > 24.0:
                continue
            for bname, blo, bhi, _ in BINS:
                if blo <= mvx < bhi:
                    pre_candidates[bname].append(dict(
                        idx=i, midx=j, name=name, mname=mname, src=src, msrc=msrc,
                        span=f"{clip_first + s0}-{clip_first + s1}",
                        sub_lo=s0, sub_hi=s1, frames=s1 - s0,
                        mvx=mvx, pz_mean=float(pz.mean()), pz_min=float(pz.min()),
                        hy_max=hy_max, shy_max=shy_max, kn_min=kn_min, elb_med=elb_med,
                        dyaw=float(np.degrees(np.ptp(np.unwrap(yaw)))),
                        vx_std=float(vx.std()),
                    ))
                    added_this_clip = True
                    break
            if added_this_clip:
                break

    print("=== Pre-filtered mirror-pair counts ===")
    for bname, *_ in BINS:
        print(f"  {bname}: {len(pre_candidates[bname])} pairs")

    # 4. Full MuJoCo geometric audit on top pre-ranked candidates per bin
    _, controller, _ = gait.scene()
    c_names = controller.layout["joint_names"]
    assert c_names == jnames, "Joint order mismatch!"
    geo = Geometry(c_names)
    m_geo, d_geo = geo.model, geo.data
    lf_b, rf_b = geo.feet
    lf_mesh = geo.mesh_geom("left_ankle_roll_link")
    rf_mesh = geo.mesh_geom("right_ankle_roll_link")
    pelvis_b = m_geo.body("pelvis").id
    torso_b = geo.torso
    upper_body = [geo.mesh_geom(nm) for nm in ("pelvis", "torso_link", "backpack_base_link")]
    hand_targets = [geo.hip_leg + upper_body + [other] for other in reversed(geo.hands)]

    def audit_clip(idx: int, sub_lo: int, sub_hi: int):
        lo = int(starts[idx]) + sub_lo
        hi = int(starts[idx]) + sub_hi
        poses = np.column_stack((pos[lo:hi], quat[lo:hi], jpos[lo:hi]))
        # Subsample every 2 frames (25 Hz) for fast exact MuJoCo collision audit
        sub = poses[::2]
        dys, fgaps, hgaps, soles, tps = [], [], [], [], []
        for p in sub:
            geo.place(p)
            yaw = heading(p[3:7])
            c_, s_ = np.cos(yaw), np.sin(yaw)
            Ry = np.array([[c_, -s_, 0.0], [s_, c_, 0.0], [0.0, 0.0, 1.0]])
            lf = Ry.T @ (d_geo.xpos[lf_b] - d_geo.xpos[pelvis_b])
            rf = Ry.T @ (d_geo.xpos[rf_b] - d_geo.xpos[pelvis_b])
            dys.append((lf[1] - rf[1]) * 100.0)
            fgaps.append(mujoco.mj_geomDistance(m_geo, d_geo, lf_mesh, rf_mesh, 0.5, None) * 1000.0)
            hg = min(
                mujoco.mj_geomDistance(m_geo, d_geo, hand, part, 0.15, None)
                for hand, parts in zip(geo.hands, hand_targets)
                for part in parts
            )
            hgaps.append(hg * 1000.0)
            s_z = [
                min(
                    d_geo.geom_xpos[g, 2] - m_geo.geom_size[g, 0] - m_geo.geom_size[g, 1] * abs(d_geo.geom_xmat[g, 8])
                    for g in grp
                )
                for grp in geo.soles
            ]
            soles.append(max(s_z) * 1000.0)
            R_t = d_geo.xmat[torso_b].reshape(3, 3)
            zt = Ry.T @ R_t[:, 2]
            tps.append(np.degrees(np.arctan2(zt[0], zt[2])))
        return dict(
            dy_med_cm=round(float(np.median(dys)), 1),
            dy_p5_cm=round(float(np.percentile(dys, 5)), 1),
            fgap_min_mm=round(float(np.min(fgaps)), 1),
            hgap_min_mm=round(float(np.min(hgaps)), 1),
            sw95_mm=round(float(np.percentile(soles, 95)), 1),
            tp_med_deg=round(float(np.median(tps)), 1),
        )

    selected_pairs = {}
    audit_summary = {}
    used_srcs = set()
    for bname, blo, bhi, want_pairs in BINS:
        cands = pre_candidates[bname]
        # Rank candidates by clean quality score before MuJoCo audit
        def pre_score(c):
            # Prefer upright pelvis, low shoulder_yaw, low hip_yaw, low dyaw, and for >=1.15 prefer jogging elbow (< 25 deg)
            s = (
                -30.0 * (c["pz_mean"] - 0.74)
                + 0.4 * c["shy_max"]
                + 0.4 * c["hy_max"]
                + 0.3 * c["dyaw"]
                + 5.0 * c["vx_std"]
            )
            if blo >= 1.15:
                # Encourage authentic jogging clips (elbow < 15 deg) in 1.15~2.20!
                s += 0.15 * max(0.0, c["elb_med"] - 5.0)
            return s

        cands.sort(key=pre_score)
        chosen = []
        used_subjects = defaultdict(int)
        for c in cands[:60]:
            if len(chosen) >= want_pairs:
                break
            if c["src"] in used_srcs:
                continue
            # Enforce recording diversity (at most 2 pairs from same subject/file stem)
            subj = c["src"].split("__")[-1].replace(".csv", "")
            if used_subjects[subj] >= 2 and len(cands) > want_pairs * 3:
                continue
            a1 = audit_clip(c["idx"], c["sub_lo"], c["sub_hi"])
            a2 = audit_clip(c["midx"], c["sub_lo"], c["sub_hi"])
            # Geometric quality gates
            hgap_min = min(a1["hgap_min_mm"], a2["hgap_min_mm"])
            fgap_min = min(a1["fgap_min_mm"], a2["fgap_min_mm"])
            sw95_min = min(a1["sw95_mm"], a2["sw95_mm"])
            tp_max = max(a1["tp_med_deg"], a2["tp_med_deg"])
            dy_med = 0.5 * (a1["dy_med_cm"] + a2["dy_med_cm"])
            # Gates: zero hand penetration (or >= -1.5 mm tolerance in 0.55~0.90), zero foot clash, clear swing lift, upright torso
            max_tp_allow = 18.0 if blo < 1.15 else 24.0
            min_dy_allow = 14.0 if blo < 0.90 else (10.0 if blo < 1.50 else 7.0)
            min_hgap_allow = -1.0 if blo < 0.90 else -0.5
            if hgap_min < min_hgap_allow or fgap_min < 5.0 or sw95_min < 15.0 or tp_max > max_tp_allow or dy_med < min_dy_allow:
                continue
            c["audit_orig"] = a1
            c["audit_mirror"] = a2
            chosen.append(c)
            used_srcs.add(c["src"])
            used_subjects[subj] += 1

        selected_pairs[bname] = chosen
        audit_summary[bname] = dict(
            pairs=len(chosen),
            clips=2 * len(chosen),
            vx_range=[round(min(x["mvx"] for x in chosen), 2), round(max(x["mvx"] for x in chosen), 2)] if chosen else [],
            pz_mean=round(float(np.mean([x["pz_mean"] for x in chosen])), 3) if chosen else None,
            tp_mean=round(float(np.mean([x["audit_orig"]["tp_med_deg"] for x in chosen])), 1) if chosen else None,
            dy_mean_cm=round(float(np.mean([x["audit_orig"]["dy_med_cm"] for x in chosen])), 1) if chosen else None,
            sw95_mean_mm=round(float(np.mean([x["audit_orig"]["sw95_mm"] for x in chosen])), 1) if chosen else None,
            shy_mean_deg=round(float(np.mean([x["shy_max"] for x in chosen])), 1) if chosen else None,
            hy_mean_deg=round(float(np.mean([x["hy_max"] for x in chosen])), 1) if chosen else None,
            elb_mean_deg=round(float(np.mean([x["elb_med"] for x in chosen])), 1) if chosen else None,
            hgap_min_mm=round(min(min(x["audit_orig"]["hgap_min_mm"], x["audit_mirror"]["hgap_min_mm"]) for x in chosen), 1) if chosen else None,
        )
        print(f"  [SELECTED {bname}] {audit_summary[bname]}")

    # 5. Build upgraded selection.json
    new_clips = list(orig_sel["clips"])
    added_count = 0
    for bname, *_ in BINS:
        for c in selected_pairs[bname]:
            first, last = map(int, c["span"].split("-"))
            for is_mirror, idx, nm, src, aud in (
                (False, c["idx"], c["name"], c["src"], c["audit_orig"]),
                (True, c["midx"], c["mname"], c["msrc"], c["audit_mirror"]),
            ):
                clip_id = re.sub(r"[^a-zA-Z0-9_]+", "_", nm).strip("_")
                new_clips.append(dict(
                    clip_id=clip_id,
                    data_source="BONES-SEED-CURATED",
                    source_id=src,
                    source_fps=50,
                    source_frame_range=[first, last],
                    source_time_s=[round(first / 50.0, 4), round(last / 50.0, 4)],
                    fps=50,
                    frames=c["frames"],
                    duration_s=round(c["frames"] / 50.0, 2),
                    target_forward_m_s=round(c["mvx"], 3),
                    phase="持续前行",
                    forward_m_s=round(c["mvx"], 6),
                    pelvis_lowest_m=round(c["pz_min"], 5),
                    pelvis_mean_m=round(c["pz_mean"], 5),
                    curated_speed_bin=bname,
                    mirrored=is_mirror,
                    audit=aud,
                    index=int(idx),
                    start=0,
                    end=int(c["frames"]),
                ))
                added_count += 1

    out_sel = dict(
        clips=new_clips,
        supplement=orig_sel.get("supplement"),
        curated_mid_high_speed=dict(
            added_clips=added_count,
            summary_by_bin=audit_summary,
        ),
    )
    (OUT_MOTIONS / "selection.json").write_text(json.dumps(out_sel, ensure_ascii=False, indent=2) + "\n")

    # 6. Verify exact NaturalWalk + ExternalMotionMatcher start counts
    reviewed = defaultdict(list)
    for row in new_clips:
        src = row["source_id"]
        if row["data_source"] == "LAFAN1":
            src = "lafan1/g1/" + src
        reviewed[src].append(row)

    horizon = 32
    phase_starts = 0
    matched_in_manifest = 0
    base = 0
    for name, end in zip(names, ends.tolist()):
        src, span = name.rsplit("@", 1)
        first, last = map(int, span.split("-"))
        for row in reviewed[src]:
            lo, hi = [round(t * 50) for t in row["source_time_s"]]
            lo, hi = base + max(first, lo) - first, base + min(last, hi) - first
            lookahead_end = end if row.get("teacher_lookahead_in_clip") else hi
            for frame in range(base + 4, end - 45 - horizon, 5):
                if lo + 4 <= frame < hi and frame + 45 + horizon < lookahead_end:
                    phase_starts += 1
                    if src in manifest_allowed:
                        matched_in_manifest += 1
        base = end

    report = dict(
        base_selection_clips=len(orig_sel["clips"]),
        added_mid_high_clips=added_count,
        total_selection_clips=len(new_clips),
        total_reviewed_phase_starts=phase_starts,
        manifest_matched_phase_starts=matched_in_manifest,
        manifest_match_exact=(phase_starts == matched_in_manifest),
        recommended_candidate_count=max(4096, ((phase_starts + 1536 + 511) // 512) * 512),
        summary_by_bin=audit_summary,
    )
    (OUT_DIR / "中高速筛选审计报告.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print("\n=== FINAL CURATION VERIFICATION ===")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    assert phase_starts == matched_in_manifest, "Mismatch between NaturalWalk starts and manifest starts!"


if __name__ == "__main__":
    main()
