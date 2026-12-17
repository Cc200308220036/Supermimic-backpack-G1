"""基础核查与训练遥测汇总：
1. 核查 10 个检查点均含 policy_velocity.onnx（[1, 933] -> [1, 29]）
2. 核查 velocity_encoder_hidden_dims == [512, 512, 256]（metadata 与 actor.pt 权重形状双重确认）
3. 核查 084000 冻结层（obs_normalizer / goal_normalizers.motion / encoders.motion / decoder）100% 逐字节一致
4. 汇总训练遥测：omni_teacher_pool 侧移/倒走命中率（累计 + 分段）、stance_width 的 dy / k-f / |hy| / toe_in / knee_inward
"""
import json
import os
import re
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import onnx
import torch

EXP_DIR = Path("/home/jeir/cyw/SuperMimic_ws/G1_work/runs/unified-084000-clean-omni-512-20261215")
CKPT_DIR = EXP_DIR / "logs/SuperMimic-GenCoord-G1/2026-12-15_15-23-49/checkpoints"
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
        meta_path = ckpt / "metadata.json"

        meta = json.loads(meta_path.read_text())
        runner = meta.get("runner", {})
        hidden_dims = runner.get("velocity_encoder_hidden_dims")
        vel_enc_only = runner.get("velocity_encoder_only")
        train_shared_dec = runner.get("train_shared_decoder")

        # ONNX check
        onnx_exists = onnx_path.is_file()
        onnx_in, onnx_out, onnx_coord = None, None, None
        if onnx_exists:
            m_onnx = onnx.load(str(onnx_path))
            onnx_in = [[d.dim_value for d in i.type.tensor_type.shape.dim] for i in m_onnx.graph.input]
            onnx_out = [[d.dim_value for d in o.type.tensor_type.shape.dim] for o in m_onnx.graph.output]
            props = {p.key: p.value for p in m_onnx.metadata_props}
            onnx_coord = props.get("velocity_coordinates")

        # Byte-exact check on frozen layers
        sd = torch.load(actor_path, map_location="cpu", weights_only=False)
        ckpt_frozen_keys = sorted(k for k in sd.keys() if k.startswith(FROZEN_PREFIXES))
        key_match = ckpt_frozen_keys == frozen_keys
        diff_keys = []
        diff_bytes = 0
        for k in frozen_keys:
            if k not in sd:
                diff_keys.append(k)
                continue
            b = sd[k].detach().cpu().contiguous().numpy().tobytes()
            if b != base_bytes[k]:
                diff_keys.append(k)
                diff_bytes += abs(len(b) - len(base_bytes[k])) + sum(x != y for x, y in zip(b, base_bytes[k]))

        # Inspect velocity encoder linear layer shapes
        vel_linear_shapes = [
            list(sd[k].shape)
            for k in sorted(sd.keys())
            if k.startswith("encoders.velocity.") and k.endswith(".weight") and sd[k].ndim == 2
        ]
        # LayerNorm weights are 1D; Linear weights are 2D: [512, in], [512, 512], [256, 512], [32, 256] (or similar)
        vel_enc_params = sum(sd[k].numel() for k in sd if k.startswith("encoders.velocity."))

        # Telemetry
        omni = meta.get("external_motion_matches", {}).get("omni_teacher_pool", {})
        so = int(omni.get("side_offered", 0))
        sm = int(omni.get("side_matched", 0))
        ro = int(omni.get("reverse_offered", 0))
        rm = int(omni.get("reverse_matched", 0))
        side_pct = round(100.0 * sm / so, 2) if so > 0 else None
        rev_pct = round(100.0 * rm / ro, 2) if ro > 0 else None

        if prev_omni is not None:
            d_so = so - prev_omni["side_offered"]
            d_sm = sm - prev_omni["side_matched"]
            d_ro = ro - prev_omni["reverse_offered"]
            d_rm = rm - prev_omni["reverse_matched"]
            d_side_pct = round(100.0 * d_sm / d_so, 2) if d_so > 0 else None
            d_rev_pct = round(100.0 * d_rm / d_ro, 2) if d_ro > 0 else None
        else:
            d_so, d_sm, d_ro, d_rm = so, sm, ro, rm
            d_side_pct, d_rev_pct = side_pct, rev_pct
        prev_omni = dict(side_offered=so, side_matched=sm, reverse_offered=ro, reverse_matched=rm)

        sw = meta.get("stance_width_prior", {})
        sw_info = dict(
            physical_straight_samples=sw.get("physical_straight_samples"),
            dy_cm=sw.get("mean_straight_width_cm"),
            k_minus_f_cm=sw.get("mean_knee_excess_cm"),
            abs_hy_deg=sw.get("mean_abs_hip_yaw_deg"),
            narrow_pct=round(100.0 * sw["narrow_fraction"], 2) if "narrow_fraction" in sw else None,
            collision_pct=round(100.0 * sw["collision_fraction"], 3) if "collision_fraction" in sw else None,
            toe_in_pct=round(100.0 * sw["toe_in_fraction"], 2) if "toe_in_fraction" in sw else None,
            knee_inward_pct=round(100.0 * sw["knee_inward_fraction"], 2) if "knee_inward_fraction" in sw else None,
        )

        # Compute incremental stance_width if physical_straight_samples is cumulative
        if prev_sw is not None and sw_info["physical_straight_samples"] and prev_sw["physical_straight_samples"]:
            n1 = sw_info["physical_straight_samples"]
            n0 = prev_sw["physical_straight_samples"]
            dn = n1 - n0
            if dn > 0:
                sw_info["seg_dy_cm"] = round((sw_info["dy_cm"] * n1 - prev_sw["dy_cm"] * n0) / dn, 2)
                sw_info["seg_k_minus_f_cm"] = round((sw_info["k_minus_f_cm"] * n1 - prev_sw["k_minus_f_cm"] * n0) / dn, 2)
                sw_info["seg_abs_hy_deg"] = round((sw_info["abs_hy_deg"] * n1 - prev_sw["abs_hy_deg"] * n0) / dn, 2)
                sw_info["seg_toe_in_pct"] = round((sw_info["toe_in_pct"] * n1 - prev_sw["toe_in_pct"] * n0) / dn, 2)
                sw_info["seg_knee_inward_pct"] = round((sw_info["knee_inward_pct"] * n1 - prev_sw["knee_inward_pct"] * n0) / dn, 2)
        else:
            sw_info["seg_dy_cm"] = sw_info["dy_cm"]
            sw_info["seg_k_minus_f_cm"] = sw_info["k_minus_f_cm"]
            sw_info["seg_abs_hy_deg"] = sw_info["abs_hy_deg"]
            sw_info["seg_toe_in_pct"] = sw_info["toe_in_pct"]
            sw_info["seg_knee_inward_pct"] = sw_info["knee_inward_pct"]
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
            velocity_encoder_only=vel_enc_only,
            train_shared_decoder=train_shared_dec,
            vel_linear_shapes=vel_linear_shapes,
            vel_enc_params=vel_enc_params,
            frozen_key_count=len(frozen_keys),
            frozen_total_bytes=total_frozen_bytes,
            frozen_key_match=key_match,
            frozen_byte_exact=(key_match and len(diff_keys) == 0 and diff_bytes == 0),
            frozen_diff_keys=diff_keys,
            omni_teacher_pool=dict(
                starts=omni.get("starts"),
                side_offered=so,
                side_matched=sm,
                side_hit_pct=side_pct,
                seg_side_hit_pct=d_side_pct,
                reverse_offered=ro,
                reverse_matched=rm,
                reverse_hit_pct=rev_pct,
                seg_reverse_hit_pct=d_rev_pct,
            ),
            stance_width=sw_info,
        ))

    # Extract train.log summary (elapsed time, velocity_fall, velocity reward curve at checkpoints)
    log_text = (EXP_DIR / "train.log").read_text(errors="ignore")
    elapsed_matches = re.findall(r"Time elapsed:\s*([0-9:]+)", log_text)
    vel_rew_matches = re.findall(r"Episode_Reward/velocity:\s*([-0-9.]+)", log_text)
    vel_fall_matches = re.findall(r"Episode_Termination/velocity_fall:\s*([-0-9.]+)", log_text)

    summary = dict(
        base_084000=str(BASE_084000),
        checkpoint_count=len(rows),
        all_have_onnx=all(r["onnx_exists"] for r in rows),
        all_onnx_io_ok=all(r["onnx_in"] == [[1, 933]] and r["onnx_out"] == [[1, 29]] for r in rows),
        all_hidden_dims_512_512_256=all(r["velocity_encoder_hidden_dims"] == [512, 512, 256] for r in rows),
        all_frozen_byte_exact=all(r["frozen_byte_exact"] for r in rows),
        frozen_key_count=len(frozen_keys),
        frozen_total_bytes=total_frozen_bytes,
        train_elapsed=elapsed_matches[-1] if elapsed_matches else None,
        final_vel_reward=float(vel_rew_matches[-1]) if vel_rew_matches else None,
        final_vel_fall=float(vel_fall_matches[-1]) if vel_fall_matches else None,
        checkpoints=rows,
    )

    out_path = EVAL_DIR / "基础核查与遥测.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(f"Saved -> {out_path}")
    print(f"Checkpoints: {summary['checkpoint_count']}, ONNX: {summary['all_have_onnx']}, IO_OK: {summary['all_onnx_io_ok']}, "
          f"Hidden512: {summary['all_hidden_dims_512_512_256']}, FrozenByteExact: {summary['all_frozen_byte_exact']} "
          f"({summary['frozen_key_count']} tensors, {summary['frozen_total_bytes']} bytes)")
    print(f"Elapsed: {summary['train_elapsed']}, final vel_reward: {summary['final_vel_reward']}, final vel_fall: {summary['final_vel_fall']}")
    print("\nStep       | vel_params | side_hit%(cum/seg) | rev_hit%(cum/seg)  | dy(cm) cum/seg | k-f(cm) cum/seg | |hy|(°) cum/seg | toe_in% seg | kn_in% seg")
    for r in rows:
        o = r["omni_teacher_pool"]
        s = r["stance_width"]
        print(f"{r['checkpoint']} | {r['vel_enc_params']:10d} | {o['side_hit_pct']:5.2f} / {o['seg_side_hit_pct']:5.2f}      | "
              f"{o['reverse_hit_pct']:5.2f} / {o['seg_reverse_hit_pct']:5.2f}      | "
              f"{s['dy_cm']:5.2f} / {s['seg_dy_cm']:5.2f}  | {s['k_minus_f_cm']:+5.2f} / {s['seg_k_minus_f_cm']:+5.2f}   | "
              f"{s['abs_hy_deg']:5.2f} / {s['seg_abs_hy_deg']:5.2f}   | {s['seg_toe_in_pct']:6.2f}      | {s['seg_knee_inward_pct']:6.2f}")


if __name__ == "__main__":
    main()
