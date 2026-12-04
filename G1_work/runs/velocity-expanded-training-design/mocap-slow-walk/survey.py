"""从已有库检索直行区间，按躯干、左右交替和摆臂筛选候选。"""

import argparse
import sys
from pathlib import Path
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "palm-comparison"))

from prepare_slow_walk import (  # noqa: E402
    cfg,
    Geometry,
    poses_of,
    DT,
    forward_axis,
    heading,
    correlation,
)
from data_tools.bones_seed import joint_names  # noqa: E402

work = HERE.parents[2]
p = work / "data/normal-forward-walk"
known = json.loads((p / "selection.json").read_text())["clips"]
hold = set(
    json.loads(Path(cfg["inputs"]["existing_exclusions"]).read_text())[
        "excluded_sources"
    ]
) | set(cfg["inputs"]["added_excluded_sources"])
scan = json.loads(
    next(
        (work / "runs").rglob("low-speed-demonstrations/library-scan.json")
    ).read_text()
)["candidates"]
scan = [
    r
    for r in scan
    if r["category"] == "Basic Locomotion Neutral"
    and r["window_s"] == 2
    and r["target_speed"] >= 0.3
    and not r["holdout"]
    and r["source"] not in hold
    and "walk" in r["source"].lower()
    and r["longest_span_s"] >= 3.4
    and abs(r["mean_velocity"][1]) < 0.042
    and abs(r["net_yaw_deg"]) < 13
]
jobs = []
for r in known:
    if r["phase"] == "持续前行":
        full = ("lafan1/g1/" if r["data_source"] == "LAFAN1" else "") + r["source_id"]
        if full not in hold:
            jobs.append(
                dict(
                    id=full,
                    path=str(p / r["path"]),
                    lo=0,
                    hi=r["frames"],
                    raw_span=r["source_frame_range"],
                    raw_fps=r["source_fps"],
                    dataset=r["data_source"],
                )
            )
for s in sorted(set(x["source"] for x in scan)):
    choices = sorted(
        (x for x in scan if x["source"] == s),
        key=lambda x: (x["longest_span_s"], -abs(x["mean_velocity"][1])),
        reverse=True,
    )
    r = choices[0]
    a, b = r["longest_start_range"]
    center = sum(r["frame_range"]) // 2
    lo = max(a, center - 220)
    hi = min(b + 100, lo + 450)
    if hi - lo < 170:
        lo = max(a, hi - 220)
    jobs.append(
        dict(
            id=s,
            path=str(work / r["path"]),
            lo=lo,
            hi=hi,
            raw_span=[lo, hi],
            raw_fps=50,
            dataset="BONES-SEED",
        )
    )


def init():
    global g
    g = Geometry(joint_names())


def one(row):
    with np.load(row["path"]) as z:
        if z["joint_names"].tolist() != joint_names():
            return None
        q = poses_of(z)[row["lo"] : row["hi"]].astype(float)
    if len(q) < 115:
        return None
    f, a, sole, tilt, _ = g.inspect(q)
    unit = forward_axis(q[:, 3:7])
    lead = np.sum((f[:, 0, :2] - f[:, 1, :2]) * unit, axis=1)
    yaw = np.unwrap(heading(q[:, 3:7]))
    diff = np.gradient(q[:, :2], DT, axis=0)
    sizes = (
        [len(q)] if len(q) < 205 else sorted(set((min(len(q), 220), min(len(q), 345))))
    )
    cand = []
    for length in sizes:
        for lo in range(0, len(q) - length + 1, 15):
            hi = lo + length
            ix = slice(lo, hi)
            vx = np.sum(diff[ix] * unit[ix], axis=1)
            vy = np.sum(diff[ix] * unit[ix][:, [1, 0]] * [-1, 1], axis=1)
            if not (
                0.235 < vx.mean() < 0.86
                and abs(vy.mean()) < 0.057
                and abs(np.rad2deg(yaw[hi - 1] - yaw[lo])) < 14
            ):
                continue
            flag = lead[ix][abs(lead[ix]) > 0.027] > 0
            switches = int(np.count_nonzero(np.diff(flag)))
            if (
                switches < 3
                or np.percentile(tilt[ix], 95) > 22
                or q[ix, 2].min() < 0.70
            ):
                continue
            corr = correlation(f[ix], a[ix], q[ix], slice(None))
            if min(corr) < 0.28:
                continue
            side_share = (lead[ix] > 0.02).mean()
            rev_share = (lead[ix] < -0.02).mean()
            if min(side_share, rev_share) < 0.19:
                continue
            lift = np.percentile(
                sole[ix] - np.percentile(sole[ix], 15, axis=0), 93, axis=0
            )
            if min(lift) < 0.017:
                continue
            score = (
                min(corr)
                + 0.04 * min(switches, 7)
                - 0.04 * np.percentile(tilt[ix], 95)
                - 1.5 * abs(vy.mean())
                - abs(side_share - rev_share)
            )
            cand.append((score, lo, hi, vx.mean(), vy.mean(), switches, corr, lift))
    if not cand:
        return None
    cand.sort(key=lambda x: x[0], reverse=True)
    for score, lo, hi, vx, vy, sw, corr, lift in cand[:3]:
        h = g.inspect(q[lo:hi], True)[-1].min(axis=0)
        if min(h) < -0.007:
            continue
        a0 = row["lo"] + lo
        b0 = row["lo"] + hi
        raw0 = row["raw_span"][0] + lo * row["raw_fps"] / 50
        raw1 = row["raw_span"][0] + hi * row["raw_fps"] / 50
        return row | dict(
            window=[a0, b0],
            acquisition_s=[raw0 / row["raw_fps"], raw1 / row["raw_fps"]],
            speed=float(vx),
            side=float(vy),
            switches=sw,
            corr=corr,
            score=float(score),
            gap_mm=(1000 * h).tolist(),
            lift_mm=(1000 * lift).tolist(),
            tilt_p95_deg=float(np.percentile(tilt[lo:hi], 95)),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    print("预选片段数", len(jobs), flush=True)
    with ProcessPoolExecutor(max_workers=8, initializer=init) as pool:
        rows = [r for r in pool.map(one, jobs, chunksize=3) if r]
    rows.sort(key=lambda x: x["score"], reverse=True)
    output.write_text(
        json.dumps(
            dict(screened=len(jobs), candidates=rows), ensure_ascii=False, indent=2
        )
        + "\n"
    )
    print("入选", len(rows), flush=True)
    for r in rows[:45]:
        print(
            r["id"],
            r["acquisition_s"],
            round(r["speed"], 3),
            np.round(r["corr"], 2),
            np.round(r["gap_mm"], 1),
            round(r["tilt_p95_deg"], 1),
            r["switches"],
            round(r["score"], 2),
        )
