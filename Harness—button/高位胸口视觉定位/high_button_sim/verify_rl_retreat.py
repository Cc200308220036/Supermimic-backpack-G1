#!/usr/bin/env python3
"""Verify RL-driven retreat + online force baseline tare in MuJoCo closed-loop sim
under both nominal and Real-G1 heavy high-arm load (+2.1 Nm shoulder pitch load).
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np

SIM_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SIM_DIR))

from run_high_sim import REAL_ROBOT_ARM_LOAD_NM, build_fast_policy_infer, run_high_case

# Reproduces real G1 runs/high-remote-srdl7cet (~2.1 Nm unmodeled shoulder load -> +5 N air bias)
REAL_G1_HEAVY_LOAD_NM = np.array([2.10, 0.50, 0.80, 0.49, 0.30, 0.10, 0.15], dtype=float)


def main():
    infer_fn = build_fast_policy_infer()
    cases = [
        # Real-G1 heavy load suite
        ("air_real21",  (0.44, -0.04), 1.31, "air",  REAL_G1_HEAVY_LOAD_NM),
        ("wall_real21", (0.44, -0.04), 1.31, "wall", REAL_G1_HEAVY_LOAD_NM),
        ("cap_nom_r21", (0.44, -0.04), 1.31, "cap",  REAL_G1_HEAVY_LOAD_NM),
        ("cap_hiZ_r21", (0.44, -0.04), 1.37, "cap",  REAL_G1_HEAVY_LOAD_NM),
        ("cap_far_r21", (0.47, -0.04), 1.31, "cap",  REAL_G1_HEAVY_LOAD_NM),
        ("cap_nr_r21",  (0.42, -0.04), 1.31, "cap",  REAL_G1_HEAVY_LOAD_NM),
        # Nominal load suite
        ("air_nom",     (0.44, -0.04), 1.31, "air",  REAL_ROBOT_ARM_LOAD_NM),
        ("wall_nom",    (0.44, -0.04), 1.31, "wall", REAL_ROBOT_ARM_LOAD_NM),
        ("cap_nom",     (0.44, -0.04), 1.31, "cap",  REAL_ROBOT_ARM_LOAD_NM),
        ("cap_loZ_nom", (0.44, -0.04), 1.27, "cap",  REAL_ROBOT_ARM_LOAD_NM),
        ("cap_yp6_nom", (0.44, +0.06), 1.31, "cap",  REAL_ROBOT_ARM_LOAD_NM),
        ("cap_ym12_nom",(0.44, -0.12), 1.31, "cap",  REAL_ROBOT_ARM_LOAD_NM),
    ]
    rows = []
    all_ok = True
    print(f"{'CASE':<13} {'STATUS':<11} {'REASON':<28} {'STROKE':>6} {'TRIG':>6} {'TRUE_F':>6} {'RET_dZ':>6} {'TILT':>5} {'SLIP':>5} {'PASS':>5}", flush=True)
    for name, xy, zg, fix, load in cases:
        summary, extra = run_high_case(
            name,
            target_xy_pelvis=xy,
            target_z_ground=zg,
            fixture=fix,
            stop_force_n=12.0,
            gravity_ff_scale=0.0,
            gravity_ff_retreat=0.0,
            arm_load_nm=load,
            infer_fn=infer_fn,
        )
        trace = extra["trace"]
        stages = np.asarray(trace["stage"])
        steps = np.asarray(trace["step"])
        err_xyz = np.asarray(trace["err_xyz_mm"], dtype=float)
        ret_mask = (stages == "撤离") & (steps <= 238)
        ret_z_max = float(np.max(err_xyz[ret_mask, 2])) if np.any(ret_mask) else 0.0
        ret_z_min = float(np.min(err_xyz[ret_mask, 2])) if np.any(ret_mask) else 0.0
        summary["retreat_z_max_mm"] = round(ret_z_max, 2)
        summary["retreat_z_min_mm"] = round(ret_z_min, 2)

        status = summary["status"]
        reason = str(summary.get("return_reason", ""))
        stroke = float(summary.get("cap_travel_mm", 0.0))
        trig_f = summary.get("trigger_force_est_n")
        trig_s = f"{trig_f:6.1f}" if trig_f is not None else "   N/A"
        true_f = max(float(summary.get("true_cap_force_peak_n", 0.0)), float(summary.get("true_wall_force_peak_n", 0.0)))
        droop = summary.get("retreat_max_abs_dz_mm")
        droop_s = f"{droop:6.1f}" if droop is not None else "   N/A"
        tilt = float(summary.get("peak_torso_tilt_deg", 0.0))
        slip = float(summary.get("max_foot_slip_mm", 0.0))
        stood = bool(summary.get("stood_cleanly", False))
        if fix == "air":
            ok = stood and not summary.get("reached_force_setpoint", False) and ret_z_max < 60.0
        elif fix == "wall":
            ok = stood and summary.get("reached_force_setpoint", False) and ret_z_max < 60.0
        else:
            ok = stood and stroke >= 12.0 and ret_z_max < 60.0
        all_ok = all_ok and ok
        summary["pass"] = ok
        rows.append(summary)
        print(
            f"{name:<13} {status:<11} {reason[:26]:<28} {stroke:6.1f} {trig_s} {true_f:6.1f} {droop_s} {tilt:5.1f} {slip:5.1f} {'OK' if ok else 'FAIL':>5} (retZ:[{ret_z_min:+.0f},{ret_z_max:+.0f}]mm)",
            flush=True,
        )
    out_path = SIM_DIR / "results/rl_retreat_verification.json"
    out_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    print(f"\nALL_OK={all_ok} saved={out_path}", flush=True)


if __name__ == "__main__":
    main()
