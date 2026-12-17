"""汇总 10 个检查点的 4 朝向开环评测结果到 开环核心指标.json。"""
import json
from pathlib import Path
import numpy as np

EVAL_DIR = Path("/home/jeir/cyw/SuperMimic_ws/G1_work/runs/unified-084000-clean-omni-512-20261215/evaluation")


def main():
    out = {}
    for step_dir in sorted(EVAL_DIR.glob("step-*")):
        if not step_dir.is_dir():
            continue
        mpath = step_dir / "metrics.json"
        if not mpath.is_file():
            continue
        m = json.loads(mpath.read_text())
        out[step_dir.name] = {}
        for r in ("slow", "long-030"):
            cs = [c for c in m["cases"] if c["case"] == r]
            if not cs:
                continue
            out[step_dir.name][r] = dict(
                n=len(cs),
                completed=sum(1 for c in cs if c["completed"]),
                settled=sum(1 for c in cs if c["settled_last_s"]),
                speed_mae=round(float(np.mean([c["speed_mae_m_s"] for c in cs if c["speed_mae_m_s"] is not None])), 4),
                lat_max_m=round(float(np.mean([c["lateral_max_abs_m"] for c in cs])), 4),
                yaw_max_deg=round(float(np.mean([c["yaw_max_abs_deg"] for c in cs])), 4),
                slip_m_s=round(float(np.mean([c["support_slip_mean_m_s"] for c in cs if c["support_slip_mean_m_s"] is not None])), 4),
                hand_min_mm=round(float(np.min([min(c["hand_to_body_min_mm"]) for c in cs])), 4),
                swing_p90_mm=round(float(np.mean([np.mean([x for x in c["swing_height_p90_mm"] if x is not None]) for c in cs])), 4),
                arm_opp_corr=round(float(np.mean([c["arm_opposite_correlation"] for c in cs if c["arm_opposite_correlation"] is not None])), 4),
                sh_pitch_range_deg=round(float(np.mean([np.mean(c["shoulder_pitch_range_deg"]) for c in cs if c["shoulder_pitch_range_deg"] is not None])), 4),
                pelvis_min_m=round(float(np.min([c["tilt_pelvis_min_m"] for c in cs])), 4),
                torso_max_tilt_deg=round(float(np.max([c["torso_max_tilt_deg"] for c in cs if c["torso_max_tilt_deg"] is not None])), 4),
            )
    out_path = EVAL_DIR / "开环核心指标.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
    print(f"Saved -> {out_path}")
    print("\nStep       | slow: ok/set  mae    lat(m) yaw(°) slip   hmin  swg   corr  tilt | long: ok/set  mae    lat(m) yaw(°) slip   hmin  swg   corr  tilt")
    for k, v in out.items():
        s, l = v["slow"], v["long-030"]
        print(f"{k} | {s['completed']}/{s['settled']} {s['speed_mae']:.4f} {s['lat_max_m']:6.3f} {s['yaw_max_deg']:6.2f} {s['slip_m_s']:.4f} {s['hand_min_mm']:5.1f} {s['swing_p90_mm']:5.1f} {s['arm_opp_corr']:5.2f} {s['torso_max_tilt_deg']:5.1f}"
              f" | {l['completed']}/{l['settled']} {l['speed_mae']:.4f} {l['lat_max_m']:6.3f} {l['yaw_max_deg']:6.2f} {l['slip_m_s']:.4f} {l['hand_min_mm']:5.1f} {l['swing_p90_mm']:5.1f} {l['arm_opp_corr']:5.2f} {l['torso_max_tilt_deg']:5.1f}")


if __name__ == "__main__":
    main()
