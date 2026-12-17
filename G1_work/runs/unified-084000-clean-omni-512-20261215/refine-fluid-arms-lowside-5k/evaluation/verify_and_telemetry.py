"""基础核查与训练遥测汇总（refine-fluid-arms-lowside-5k 全部 5 个检查点）。"""
import json
import os
import re
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import onnx
import torch

EXP_DIR = Path("/home/jeir/cyw/SuperMimic_ws/G1_work/runs/unified-084000-clean-omni-512-20261215/refine-fluid-arms-lowside-5k")
CKPT_DIR = EXP_DIR / "logs/SuperMimic-GenCoord-G1/2026-12-15_22-16-25/checkpoints"
BASE_084000 = Path("/home/jeir/cyw/SuperMimic_ws/checkpoint_test/motion-10frames-round-084000/actor.pt")
EVAL_DIR = EXP_DIR / "evaluation"
EVAL_DIR.mkdir(parents=True, exist_ok=True)

FROZEN_PREFIXES = (
    "obs_normalizer.",
    "goal_normalizers.motion.",
    "encoders.motion.",
    "decoder.",
)


def main():
    base_sd = torch.load(BASE_084000, map_location="cpu", weights_only=False)
    frozen_keys = sorted(k for k in base_sd.keys() if k.startswith(FROZEN_PREFIXES))
    base_bytes = {k: base_sd[k].detach().cpu().contiguous().numpy().tobytes() for k in frozen_keys}
    total_frozen_bytes = sum(len(b) for b in base_bytes.values())

    ckpts = sorted(CKPT_DIR.glob("step-*"))
    rows = []
    prev_omni = None
    prev_sw = None

    for ckpt in ckpts:
        onnx_path = ckpt / "policy_velocity.onnx"
        actor_path = ckpt / "actor.pt"
        meta = json.loads((ckpt / "metadata.json").read_text())
        runner = meta.get("runner", {})
        hidden_dims = runner.get("velocity_encoder_hidden_dims")

        onnx_exists = onnx_path.is_file()
        onnx_in, onnx_out, onnx_coord = None, None, None
        if onnx_exists:
            m_onnx = onnx.load(str(onnx_path))
            onnx_in = [[d.dim_value for d in i.type.tensor_type.shape.dim] for i in m_onnx.graph.input]
            onnx_out = [[d.dim_value for d in o.type.tensor_type.shape.dim] for o in m_onnx.graph.output]
            props = {p.key: p.value for p in m_onnx.metadata_props}
            onnx_coord = props.get("velocity_coordinates")

        sd = torch.load(actor_path, map_location="cpu", weights_only=False)
        ckpt_frozen_keys = sorted(k for k in sd.keys() if k.startswith(FROZEN_PREFIXES))
        key_match = ckpt_frozen_keys == frozen_keys
        diff_keys = [
            k for k in frozen_keys
            if k not in sd or sd[k].detach().cpu().contiguous().numpy().tobytes() != base_bytes[k]
        ]
        vel_enc_params = sum(sd[k].numel() for k in sd if k.startswith("encoders.velocity."))

        omni = meta.get("external_motion_matches", {}).get("omni_teacher_pool", {})
        so, sm = int(omni.get("side_offered", 0)), int(omni.get("side_matched", 0))
        ro, rm = int(omni.get("reverse_offered", 0)), int(omni.get("reverse_matched", 0))
        side_pct = round(100.0 * sm / so, 2) if so else None
        rev_pct = round(100.0 * rm / ro, 2) if ro else None
        if prev_omni is not None:
            d_so, d_sm = so - prev_omni["side_offered"], sm - prev_omni["side_matched"]
            d_ro, d_rm = ro - prev_omni["reverse_offered"], rm - prev_omni["reverse_matched"]
            d_side_pct = round(100.0 * d_sm / d_so, 2) if d_so else None
            d_rev_pct = round(100.0 * d_rm / d_ro, 2) if d_ro else None
        else:
            d_side_pct, d_rev_pct = side_pct, rev_pct
        prev_omni = dict(side_offered=so, side_matched=sm, reverse_offered=ro, reverse_matched=rm)

        sw = meta.get("stance_width_prior", {})
        ub = meta.get("upper_body_prior", {})
        sw_info = dict(
            physical_straight_samples=sw.get("physical_straight_samples"),
            dy_cm=sw.get("mean_straight_width_cm"),
            k_minus_f_cm=sw.get("mean_knee_excess_cm"),
            abs_hy_deg=sw.get("mean_abs_hip_yaw_deg"),
            toe_in_pct=round(100.0 * sw["toe_in_fraction"], 2) if "toe_in_fraction" in sw else None,
            knee_inward_pct=round(100.0 * sw["knee_inward_fraction"], 2) if "knee_inward_fraction" in sw else None,
        )
        if prev_sw and sw_info["physical_straight_samples"] and prev_sw["physical_straight_samples"]:
            n1, n0 = sw_info["physical_straight_samples"], prev_sw["physical_straight_samples"]
            dn = n1 - n0
            if dn > 0:
                sw_info["seg_dy_cm"] = round((sw_info["dy_cm"] * n1 - prev_sw["dy_cm"] * n0) / dn, 2)
                sw_info["seg_k_minus_f_cm"] = round((sw_info["k_minus_f_cm"] * n1 - prev_sw["k_minus_f_cm"] * n0) / dn, 2)
                sw_info["seg_abs_hy_deg"] = round((sw_info["abs_hy_deg"] * n1 - prev_sw["abs_hy_deg"] * n0) / dn, 2)
        else:
            sw_info["seg_dy_cm"] = sw_info["dy_cm"]
            sw_info["seg_k_minus_f_cm"] = sw_info["k_minus_f_cm"]
            sw_info["seg_abs_hy_deg"] = sw_info["abs_hy_deg"]
        prev_sw = dict(sw_info)

        rows.append(dict(
            checkpoint=ckpt.name,
            continuation_steps=meta.get("continuation_steps"),
            onnx_exists=onnx_exists,
            onnx_size_mb=round(onnx_path.stat().st_size / 1e6, 2) if onnx_exists else None,
            onnx_in=onnx_in,
            onnx_out=onnx_out,
            onnx_coord=onnx_coord,
            velocity_encoder_hidden_dims=hidden_dims,
            velocity_encoder_only=runner.get("velocity_encoder_only"),
            vel_enc_params=vel_enc_params,
            frozen_byte_exact=(key_match and len(diff_keys) == 0),
            frozen_diff_keys=diff_keys,
            omni_teacher_pool=dict(
                side_offered=so, side_matched=sm, side_hit_pct=side_pct, seg_side_hit_pct=d_side_pct,
                reverse_offered=ro, reverse_matched=rm, reverse_hit_pct=rev_pct, seg_reverse_hit_pct=d_rev_pct,
            ),
            stance_width=sw_info,
            upper_body_telemetry=dict(
                mean_abs_sh_yaw_deg=ub.get("mean_moving_abs_sh_yaw_deg"),
                mean_elbow_deg=ub.get("mean_moving_elbow_deg"),
                sh_yaw_excess_pct=round(100.0 * ub["sh_yaw_excess_fraction"], 2) if "sh_yaw_excess_fraction" in ub else None,
            ),
        ))

    log_text = (EXP_DIR / "train.log").read_text(errors="ignore")
    elapsed = re.findall(r"Time elapsed:\s*([0-9:]+)", log_text)
    vel_rew = re.findall(r"Episode_Reward/velocity:\s*([-0-9.]+)", log_text)
    vel_fall = re.findall(r"Episode_Termination/velocity_fall:\s*([-0-9.]+)", log_text)

    summary = dict(
        checkpoint_count=len(rows),
        all_have_onnx=all(r["onnx_exists"] for r in rows),
        all_onnx_io_ok=all(r["onnx_in"] == [[1, 933]] and r["onnx_out"] == [[1, 29]] for r in rows),
        all_hidden_dims_512_512_256=all(r["velocity_encoder_hidden_dims"] == [512, 512, 256] for r in rows),
        all_frozen_byte_exact=all(r["frozen_byte_exact"] for r in rows),
        frozen_key_count=len(frozen_keys),
        frozen_total_bytes=total_frozen_bytes,
        train_elapsed=elapsed[-1] if elapsed else None,
        final_vel_reward=float(vel_rew[-1]) if vel_rew else None,
        final_vel_fall=float(vel_fall[-1]) if vel_fall else None,
        checkpoints=rows,
    )
    out_path = EVAL_DIR / "基础核查与遥测.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(f"Saved -> {out_path}")
    print(f"Count={summary['checkpoint_count']} ONNX={summary['all_have_onnx']} IO={summary['all_onnx_io_ok']} "
          f"H512={summary['all_hidden_dims_512_512_256']} FrozenExact={summary['all_frozen_byte_exact']} "
          f"Elapsed={summary['train_elapsed']} vel_rew={summary['final_vel_reward']} vel_fall={summary['final_vel_fall']}")
    print("\nStep       | side_hit%(cum/seg) | rev_hit%(cum/seg) | dy(cm) cum/seg | k-f(cm) cum/seg | |hy|(°) cum/seg | |sh_yaw|(°) | elbow(°)")
    for r in rows:
        o, s, u = r["omni_teacher_pool"], r["stance_width"], r["upper_body_telemetry"]
        print(f"{r['checkpoint']} | {o['side_hit_pct']:5.2f} / {o['seg_side_hit_pct']:5.2f}     | "
              f"{o['reverse_hit_pct']:5.2f} / {o['seg_reverse_hit_pct']:5.2f}    | "
              f"{s['dy_cm']:5.2f} / {s['seg_dy_cm']:5.2f}  | {s['k_minus_f_cm']:+5.2f} / {s['seg_k_minus_f_cm']:+5.2f}   | "
              f"{s['abs_hy_deg']:5.2f} / {s['seg_abs_hy_deg']:5.2f}   | {str(u['mean_abs_sh_yaw_deg']):>11s} | {str(u['mean_elbow_deg']):>8s}")


if __name__ == "__main__":
    main()
