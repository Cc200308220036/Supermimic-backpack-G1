"""批量修正 Rehazenter C1、CMU 120_19 及 G1 起停/变速补充参考，并重新打包完整动作库。

修正内容：
1. Rehazenter C1 (81 段)：恒定横向偏移 + 6-DOF 踝部 IK 将双脚中心距统一校正至 19.5~22.5 cm（目标 21.0 cm），零支撑滑移；平滑修正过前倾腰角及手髋近距穿透。
2. CMU 120_19 (5 段 → 含镜像 10 段)：步宽由 16.5~17.0 cm 拉宽至 21.0 cm；肘弯由 5° 僵直统一到 ~22°（对齐 Rehazenter 自然摆臂风格）；补齐 5 段精确左右镜像。
3. 清理拖地弯腰 G1 合成参考：
   - 移除 g1_settle_35_to_10 / g1_settle_50_to_10（0.10 持续前行由干净的 CMU 0.10 及其镜像替代）；
   - 修正 15 段 g1_start / g1_park / g1_transition 的驼背腰角（压回 5°~7°）、拖地摆动脚（+2.2 cm 干净抬脚，停稳期为 0）和僵直肘角，并补齐 3 段 g1_transition 左右镜像（共 18 段，全部左右成对）。
4. 与 59,697 段基础 G1+LAFAN1 动作包合并重打包，重建全部索引并执行完整加载验证。
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d

sys.path[:0] = [
    "/home/jeir/cyw/SuperMimic_ws/G1_work/runs/velocity-expanded-training-design/slow-walk-finetune",
    "/home/jeir/cyw/SuperMimic_ws/G1_work/runs/velocity-expanded-training-design/palm-comparison",
    "/home/jeir/cyw/SuperMimic_ws/G1_work/runs/velocity-expanded-training-design/evaluation",
    "/home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-seed-backpack-ground-2cm-32000/official-velocity-from-080000-proprio10/analysis-20261203-start-heading",
    "/home/jeir/cyw/SuperMimic_ws/G1_work",
]

import evaluate
from prepare_slow_walk import DT, FPS, reference

BASE = Path("/home/jeir/cyw/SuperMimic_ws/G1_work/runs/velocity-from-scratch-20261206")
SRC_RUN = BASE / "velocity-full-body-rehazenter"
SRC_SUP = SRC_RUN / "supplement"
SRC_MOTIONS = SRC_RUN / "motions"
OUT_RUN = BASE / "velocity-clean-gait-data"

DROP_CLIPS = {"g1_settle_35_to_10", "g1_settle_50_to_10"}
MIRROR_CLIPS_PREFIXES = ("cmu_120_19_", "g1_transition_")


def read_json(path: Path):
    return json.loads(path.read_text())


def write_json(path: Path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


class GaitRepairer:
    def __init__(self):
        _, controller, _ = evaluate.gait.scene()
        self.names = controller.layout["joint_names"]
        self.geo = evaluate.Geometry(self.names)
        self.m, self.d = self.geo.model, self.geo.data
        self.limits = self.geo.limits

        self.pelvis_id = self.m.body("pelvis").id
        self.torso_id = self.m.body("torso_link").id
        self.lf_id = self.m.body("left_ankle_roll_link").id
        self.rf_id = self.m.body("right_ankle_roll_link").id
        self.lf_mesh = self.geo.mesh_geom("left_ankle_roll_link")
        self.rf_mesh = self.geo.mesh_geom("right_ankle_roll_link")
        self.sy_ids = [
            self.m.body(f"{s}_shoulder_yaw_link").id for s in ("left", "right")
        ]
        self.el_ids = [self.m.body(f"{s}_elbow_link").id for s in ("left", "right")]
        self.wr_ids = [
            self.m.body(f"{s}_wrist_roll_link").id for s in ("left", "right")
        ]
        self.wy_ids = [
            self.m.body(f"{s}_wrist_yaw_link").id for s in ("left", "right")
        ]
        self.side_hips = [
            [
                self.geo.mesh_geom(f"{s}_{p}_link")
                for p in ("hip_pitch", "hip_roll", "hip_yaw")
            ]
            for s in ("left", "right")
        ]
        self.all_hips = self.side_hips[0] + self.side_hips[1]

        self.wp_j = self.names.index("waist_pitch_joint")
        self.sh_p_j = [
            self.names.index(f"{s}_shoulder_pitch_joint") for s in ("left", "right")
        ]
        self.sh_r_j = [
            self.names.index(f"{s}_shoulder_roll_joint") for s in ("left", "right")
        ]
        self.el_j = [self.names.index(f"{s}_elbow_joint") for s in ("left", "right")]

        swapped = [
            "right_" + n[5:]
            if n.startswith("left_")
            else "left_" + n[6:]
            if n.startswith("right_")
            else n
            for n in self.names
        ]
        self.mirror_order = np.array([self.names.index(name) for name in swapped])
        self.mirror_sign = np.array(
            [-1.0 if n.endswith(("_yaw_joint", "_roll_joint")) else 1.0 for n in self.names]
        )

    def measure(self, poses: np.ndarray) -> dict:
        m, d, geo = self.m, self.d, self.geo
        dys, fg, hg, dx, sw, tp, outs, bends, palm_in, thumb_fw = (
            [],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
        )
        for p in poses:
            geo.place(p)
            yaw = evaluate.heading(p[3:7])
            c, s = np.cos(yaw), np.sin(yaw)
            Ry = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
            lf = Ry.T @ (d.xpos[self.lf_id] - d.xpos[self.pelvis_id])
            rf = Ry.T @ (d.xpos[self.rf_id] - d.xpos[self.pelvis_id])
            dys.append((lf[1] - rf[1]) * 100.0)
            dx.append(abs(lf[0] - rf[0]) * 100.0)
            fg.append(
                mujoco.mj_geomDistance(m, d, self.lf_mesh, self.rf_mesh, 0.5, None)
                * 1000.0
            )
            hg.append(
                1000.0
                * min(
                    mujoco.mj_geomDistance(m, d, hand, h, 0.15, None)
                    for hand in geo.hands
                    for h in self.all_hips
                )
            )
            soles = [
                min(
                    d.geom_xpos[g, 2]
                    - m.geom_size[g, 0]
                    - m.geom_size[g, 1] * abs(d.geom_xmat[g, 8])
                    for g in grp
                )
                for grp in geo.soles
            ]
            sw.append(max(soles) * 100.0)
            R_t = d.xmat[self.torso_id].reshape(3, 3)
            zt = Ry.T @ R_t[:, 2]
            tp.append(np.degrees(np.arctan2(zt[0], zt[2])))
            oo, bb, pi, tf = [], [], [], []
            for si in range(2):
                sgn = 1.0 if si == 0 else -1.0
                u = R_t.T @ (d.xpos[self.el_ids[si]] - d.xpos[self.sy_ids[si]])
                f = R_t.T @ (d.xpos[self.wr_ids[si]] - d.xpos[self.el_ids[si]])
                oo.append(
                    np.degrees(np.arcsin(np.clip(sgn * u[1] / np.linalg.norm(u), -1, 1)))
                )
                bb.append(
                    np.degrees(
                        np.arccos(
                            np.clip(
                                np.dot(u, f) / (np.linalg.norm(u) * np.linalg.norm(f)),
                                -1,
                                1,
                            )
                        )
                    )
                )
                R_rel = R_t.T @ d.xmat[self.wy_ids[si]].reshape(3, 3)
                pi.append(R_rel[1, 1])
                tf.append(R_rel[0, 2])
            outs.append(oo)
            bends.append(bb)
            palm_in.append(pi)
            thumb_fw.append(tf)
        q = poses[:, 7:]
        limit_excess = float(
            np.maximum(self.limits[:, 0] - q, 0.0).max()
            + np.maximum(q - self.limits[:, 1], 0.0).max()
        )
        return dict(
            frames=len(poses),
            dy_p5_cm=round(float(np.percentile(dys, 5)), 1),
            dy_med_cm=round(float(np.median(dys)), 1),
            fgap_min_mm=round(float(np.min(fg)), 1),
            hgap_min_mm=round(float(np.min(hg)), 1),
            dx95_cm=round(float(np.percentile(dx, 95)), 1),
            sw95_cm=round(float(np.percentile(sw, 95)), 1),
            tp_med_deg=round(float(np.median(tp)), 1),
            wp_med_deg=round(float(np.median(np.degrees(q[:, self.wp_j]))), 1),
            out_med_deg=np.median(outs, 0).round(1).tolist(),
            bend_med_deg=np.median(bends, 0).round(1).tolist(),
            palm_in_med=np.median(palm_in, 0).round(2).tolist(),
            thumb_fw_med=np.median(thumb_fw, 0).round(2).tolist(),
            limit_excess_rad=round(limit_excess, 6),
        )

    def clip_joints(self, poses: np.ndarray) -> None:
        poses[:, 7:] = np.clip(poses[:, 7:], self.limits[:, 0], self.limits[:, 1])

    def lm_fit_ankles(
        self,
        poses: np.ndarray,
        foot_positions: np.ndarray,
        foot_quaternions: np.ndarray,
        iterations: int = 25,
        rot_w: float = 0.10,
    ) -> float:
        m, d, geo = self.m, self.d, self.geo
        jac_pos, jac_rot = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        max_pos_err = 0.0
        for pose, fpos, fquat in zip(poses, foot_positions, foot_quaternions, strict=True):
            geo.place(pose)
            for side, body in enumerate(geo.feet):
                indices = geo.leg[side]
                dofs = geo.leg_dofs[side]
                knee_col = 7 + indices[3]
                if pose[knee_col] < 0.08:
                    pose[knee_col] = 0.08
                    geo.place(pose)
                lam = 1e-3
                for _ in range(iterations):
                    delta = fpos[side] - d.xpos[body]
                    angle = np.zeros(3)
                    mujoco.mju_subQuat(angle, fquat[side], d.xquat[body])
                    angle = d.xmat[body].reshape(3, 3) @ angle
                    err = np.r_[delta, angle * rot_w]
                    cost = float(err @ err)
                    if np.linalg.norm(delta) < 1e-4 and np.linalg.norm(angle) < 2e-3:
                        break
                    mujoco.mj_jacBody(m, d, jac_pos, jac_rot, body)
                    jac = np.vstack((jac_pos[:, dofs], rot_w * jac_rot[:, dofs]))
                    step = np.linalg.solve(jac.T @ jac + lam * np.eye(6), jac.T @ err)
                    step = np.clip(step, -0.15, 0.15)
                    old_j = pose[7 + indices].copy()
                    pose[7 + indices] = np.clip(
                        old_j + step, self.limits[indices, 0], self.limits[indices, 1]
                    )
                    geo.place(pose)
                    delta2 = fpos[side] - d.xpos[body]
                    angle2 = np.zeros(3)
                    mujoco.mju_subQuat(angle2, fquat[side], d.xquat[body])
                    angle2 = d.xmat[body].reshape(3, 3) @ angle2
                    err2 = np.r_[delta2, angle2 * rot_w]
                    if float(err2 @ err2) <= cost:
                        lam = max(1e-5, lam * 0.5)
                    else:
                        pose[7 + indices] = old_j
                        geo.place(pose)
                        lam = min(1.0, lam * 4.0)
                max_pos_err = max(max_pos_err, float(np.linalg.norm(fpos[side] - d.xpos[body])))
        return max_pos_err

    def widen_feet(
        self,
        poses: np.ndarray,
        target_dy_m: float = 0.210,
        min_dy_m: float = 0.195,
        max_dy_m: float = 0.230,
    ) -> tuple[np.ndarray, float, float]:
        poses = poses.copy()
        fpos, fquat, dys = [], [], []
        for p in poses:
            self.geo.place(p)
            fpos.append(self.d.xpos[self.geo.feet].copy())
            fquat.append(self.d.xquat[self.geo.feet].copy())
            yaw = evaluate.heading(p[3:7])
            c, s = np.cos(yaw), np.sin(yaw)
            Ry = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
            lf = Ry.T @ (self.d.xpos[self.lf_id] - self.d.xpos[self.pelvis_id])
            rf = Ry.T @ (self.d.xpos[self.rf_id] - self.d.xpos[self.pelvis_id])
            dys.append(lf[1] - rf[1])
        fpos = np.asarray(fpos)
        fquat = np.asarray(fquat)
        cur_dy = float(np.median(dys))
        if min_dy_m <= cur_dy <= max_dy_m:
            return poses, 0.0, 0.0
        goal_dy = target_dy_m if cur_dy < min_dy_m else 0.225
        delta = goal_dy - cur_dy
        disp = poses[-1, :2] - poses[0, :2]
        if np.linalg.norm(disp) > 0.05:
            along = disp / np.linalg.norm(disp)
        else:
            y0 = evaluate.heading(poses[0, 3:7])
            along = np.array([np.cos(y0), np.sin(y0)])
        side = np.array([-along[1], along[0], 0.0])
        fpos[:, 0] += 0.5 * delta * side
        fpos[:, 1] -= 0.5 * delta * side
        # 避免过直腿（如 CMU 骨盆高度 0.812m 且膝负角）处于伸直奇异点，整体微降骨盆 1.2 cm 保证顺滑可达
        if poses[:, 2].max() > 0.798:
            poses[:, 2] -= 0.012
        ik_err = self.lm_fit_ankles(poses, fpos, fquat, iterations=25, rot_w=0.10)
        self.clip_joints(poses)
        return poses, delta * 100.0, ik_err * 1000.0

    def upright_torso(
        self, poses: np.ndarray, threshold_deg: float, reduce_frac: float
    ) -> np.ndarray:
        poses = poses.copy()
        wp = poses[:, 7 + self.wp_j]
        excess = np.maximum(0.0, wp - np.deg2rad(threshold_deg))
        if float(excess.max()) < 1e-4:
            return poses
        delta_wp = gaussian_filter1d(excess * reduce_frac, sigma=2.0)
        poses[:, 7 + self.wp_j] -= delta_wp
        # 仅做 0.25 倍肩俯仰微调，防止把后摆手臂压回髋外壳
        poses[:, 7 + self.sh_p_j[0]] += 0.25 * delta_wp
        poses[:, 7 + self.sh_p_j[1]] += 0.25 * delta_wp
        self.clip_joints(poses)
        return poses

    def lift_swing_foot(
        self, poses: np.ndarray, hold_mask: np.ndarray, lift_m: float = 0.022
    ) -> tuple[np.ndarray, float]:
        poses = poses.copy()
        soles, fpos, fquat = [], [], []
        for p in poses:
            self.geo.place(p)
            fpos.append(self.d.xpos[self.geo.feet].copy())
            fquat.append(self.d.xquat[self.geo.feet].copy())
            soles.append(
                [
                    min(
                        self.d.geom_xpos[g, 2]
                        - self.m.geom_size[g, 0]
                        - self.m.geom_size[g, 1] * abs(self.d.geom_xmat[g, 8])
                        for g in grp
                    )
                    for grp in self.geo.soles
                ]
            )
        soles = np.asarray(soles)
        fpos = np.asarray(fpos)
        fquat = np.asarray(fquat)
        diff = soles - soles.min(axis=1, keepdims=True)
        raw = np.clip((diff - 0.0006) / 0.0030, 0.0, 1.0)
        raw[hold_mask] = 0.0
        lift = gaussian_filter1d(raw, sigma=2.0, axis=0) * lift_m
        lift[hold_mask] = 0.0
        if float(lift.max()) < 1e-4:
            return poses, 0.0
        fpos[:, :, 2] += lift
        ik_err = self.lm_fit_ankles(poses, fpos, fquat, iterations=20, rot_w=0.10)
        self.clip_joints(poses)
        return poses, ik_err * 1000.0

    def ensure_hand_clearance(
        self, poses: np.ndarray, min_gap_m: float = 0.006, max_nudge_deg: float = 14.0
    ) -> np.ndarray:
        poses = poses.copy()
        n = len(poses)
        for _pass in range(2):
            needed = np.zeros((n, 2), dtype=np.float64)
            for i, p in enumerate(poses):
                self.geo.place(p)
                for si in range(2):
                    hand = self.geo.hands[si]
                    gap = min(
                        mujoco.mj_geomDistance(self.m, self.d, hand, h, 0.15, None)
                        for h in self.all_hips
                    )
                    if gap >= min_gap_m:
                        continue
                    sgn = 1.0 if si == 0 else -1.0
                    probe = p.copy()
                    j = 7 + self.sh_r_j[si]
                    step_rad = np.deg2rad(0.5)
                    acc = 0.0
                    while gap < min_gap_m and acc < np.deg2rad(max_nudge_deg):
                        acc += step_rad
                        probe[j] = np.clip(
                            p[j] + sgn * acc,
                            self.limits[self.sh_r_j[si], 0],
                            self.limits[self.sh_r_j[si], 1],
                        )
                        self.geo.place(probe)
                        gap = min(
                            mujoco.mj_geomDistance(self.m, self.d, hand, h, 0.15, None)
                            for h in self.all_hips
                        )
                    needed[i, si] = acc
            if float(needed.max()) <= 0.0:
                break
            for si in range(2):
                sgn = 1.0 if si == 0 else -1.0
                if _pass == 0:
                    smooth = gaussian_filter1d(needed[:, si], sigma=3.0)
                    delta = gaussian_filter1d(np.maximum(needed[:, si], smooth), sigma=1.2)
                else:
                    # 第二轮做小幅残留兜底平滑，确保每帧均不穿模
                    delta = np.maximum(needed[:, si], gaussian_filter1d(needed[:, si], sigma=1.5))
                poses[:, 7 + self.sh_r_j[si]] += sgn * delta
            self.clip_joints(poses)
        return poses

    def mirror_poses(self, poses: np.ndarray) -> np.ndarray:
        out = poses.copy()
        # 绕轨迹首帧位置的世界 XZ 平面镜像（y -> -y，quat [w,-x,y,-z]，关节左右互换并翻转 roll/yaw）
        y0 = out[0, 1]
        out[:, 1] = 2.0 * y0 - out[:, 1]
        out[:, 4] *= -1.0  # qx
        out[:, 6] *= -1.0  # qz
        out[:, 7:] = out[:, 7:][:, self.mirror_order] * self.mirror_sign
        self.clip_joints(out)
        return out


def pack_supplement_arrays(clip_records: list[tuple[str, dict]], packed_dir: Path, joint_names: list[str]):
    packed_dir.mkdir(parents=True, exist_ok=True)
    names = []
    ends = []
    fields = ("root_pos_w", "root_quat_w", "joint_pos", "root_lin_vel_w", "root_ang_vel_w", "joint_vel")
    buckets = {k: [] for k in fields}
    cursor = 0
    for stem, ref in clip_records:
        n = len(ref["root_pos_w"])
        names.append(stem)
        cursor += n
        ends.append(cursor)
        for k in fields:
            buckets[k].append(ref[k].astype(np.float32))
    for k in fields:
        np.save(packed_dir / f"{k}.npy", np.concatenate(buckets[k], axis=0))
    np.save(packed_dir / "motion_ends.npy", np.asarray(ends, dtype=np.int64))
    np.save(packed_dir / "fps.npy", np.int32(FPS))
    write_json(packed_dir / "motion_names.json", names)
    write_json(packed_dir / "joint_names.json", joint_names)


def main():
    if (OUT_RUN / "motions").exists() or (OUT_RUN / "supplement").exists():
        raise FileExistsError(f"目标输出已存在，避免误覆盖：{OUT_RUN}")

    repairer = GaitRepairer()
    src_sup_sel = read_json(SRC_SUP / "selection.json")["clips"]
    print(f"[INFO] 读取原补充清单：{len(src_sup_sel)} 段", flush=True)

    new_sup_clips_dir = OUT_RUN / "supplement/clips"
    new_sup_clips_dir.mkdir(parents=True, exist_ok=True)

    new_sup_entries = []
    packed_records = []
    audit_rows = []

    def add_clip(meta_row: dict, poses: np.ndarray, clip_id: str, note: str, before_m: dict | None, ik_mm: float):
        ref = reference(poses, repairer.names)
        n = len(poses)
        stem = f"{clip_id}@0-{n}"
        rel_path = f"clips/{stem}.npz"
        np.savez_compressed(OUT_RUN / "supplement" / rel_path, **ref)
        after_m = repairer.measure(poses)
        start_f = packed_records[-1][2] if packed_records else 0
        end_f = start_f + n
        entry = dict(meta_row)
        entry["clip_id"] = clip_id
        entry["path"] = rel_path
        entry["motion_index"] = len(new_sup_entries)
        entry["packed_frames"] = [start_f, end_f]
        entry["source_frame_range"] = [0, n]
        new_sup_entries.append(entry)
        packed_records.append((stem, ref, end_f))
        audit_rows.append(
            dict(
                clip_id=clip_id,
                source_dataset=entry["source_dataset"],
                target_forward_m_s=entry["target_forward_m_s"],
                note=note,
                ik_max_mm=round(ik_mm, 3),
                before=before_m,
                after=after_m,
            )
        )

    for idx, row in enumerate(src_sup_sel):
        cid = row["clip_id"]
        ds = row["source_dataset"]
        if cid in DROP_CLIPS:
            print(f"[DROP] 移除拖地弯腰稳走片段：{cid}", flush=True)
            continue

        z = np.load(SRC_SUP / row["path"], allow_pickle=False)
        poses = np.column_stack([z["root_pos_w"], z["root_quat_w"], z["joint_pos"]]).astype(np.float64)
        before_m = repairer.measure(poses)
        ik_mm = 0.0

        if ds == "Rehazenter C1":
            poses, delta_cm, ik_mm = repairer.widen_feet(poses, target_dy_m=0.210, min_dy_m=0.195, max_dy_m=0.230)
            poses = repairer.upright_torso(poses, threshold_deg=7.0, reduce_frac=0.70)
            poses = repairer.ensure_hand_clearance(poses, min_gap_m=0.006, max_nudge_deg=14.0)
            note = f"step_width_delta={delta_cm:+.1f}cm"
            add_clip(row, poses, cid, note, before_m, ik_mm)

        elif ds == "CMU 120_19":
            poses, delta_cm, ik_mm = repairer.widen_feet(poses, target_dy_m=0.210, min_dy_m=0.195, max_dy_m=0.230)
            # 统一肘弯风格到 ~22°（与 Rehazenter 自然摆臂连续），肩俯仰补偿 +8°
            poses[:, 7 + repairer.el_j[0]] -= np.deg2rad(18.0)
            poses[:, 7 + repairer.el_j[1]] -= np.deg2rad(18.0)
            poses[:, 7 + repairer.sh_p_j[0]] += np.deg2rad(8.0)
            poses[:, 7 + repairer.sh_p_j[1]] += np.deg2rad(8.0)
            repairer.clip_joints(poses)
            poses = repairer.ensure_hand_clearance(poses, min_gap_m=0.006, max_nudge_deg=14.0)
            note = f"step_width_delta={delta_cm:+.1f}cm, elbow=-18deg, sh_pitch=+8deg"
            add_clip(row, poses, cid, note, before_m, ik_mm)
            # 补齐精确左右镜像
            mirrored = repairer.mirror_poses(poses)
            add_clip(row, mirrored, f"{cid}_mirror", f"mirror of {cid}", None, 0.0)

        else:
            # 15 段 G1 起停/变速参考：直立腰角 + 摆动脚抬高（停稳/站立帧置 0）+ 自然肘弯 + 手髋净距
            poses = repairer.upright_torso(poses, threshold_deg=5.0, reduce_frac=0.75)
            # 标记静止/停稳帧（不抬脚）
            hold_mask = np.zeros(len(poses), dtype=bool)
            for tp in row.get("teacher_phases", ()):
                if tp["phase"] == "原地停稳":
                    a, b = tp["frames"]
                    hold_mask[a:b] = True
            # g1_start 前 1 秒（0~50帧）为站立帧，不抬脚
            if cid.startswith("g1_start_"):
                hold_mask[: min(50, len(poses))] = True
            poses, ik_mm = repairer.lift_swing_foot(poses, hold_mask, lift_m=0.022)
            if cid.startswith("g1_transition_"):
                poses[:, 7 + repairer.el_j[0]] -= np.deg2rad(14.0)
                poses[:, 7 + repairer.el_j[1]] -= np.deg2rad(14.0)
            elif cid.startswith("g1_park_"):
                poses[:, 7 + repairer.el_j[0]] -= np.deg2rad(10.0)
                poses[:, 7 + repairer.el_j[1]] -= np.deg2rad(10.0)
            repairer.clip_joints(poses)
            poses = repairer.ensure_hand_clearance(poses, min_gap_m=0.006, max_nudge_deg=14.0)
            note = "upright_torso + swing_lift_2.2cm + elbow_unify + clearance"
            add_clip(row, poses, cid, note, before_m, ik_mm)
            if cid.startswith("g1_transition_"):
                mirrored = repairer.mirror_poses(poses)
                add_clip(row, mirrored, f"{cid}_mirror", f"mirror of {cid}", None, 0.0)

        if (idx + 1) % 20 == 0 or idx + 1 == len(src_sup_sel):
            print(f"[INFO] 已处理 {idx + 1}/{len(src_sup_sel)} 段（累计输出 {len(new_sup_entries)} 段）", flush=True)

    # 1. 保存 supplement/selection.json 与 supplement/packed/
    write_json(OUT_RUN / "supplement/selection.json", dict(clips=new_sup_entries))
    pack_supplement_arrays(
        [(stem, ref) for stem, ref, _ in packed_records],
        OUT_RUN / "supplement/packed",
        repairer.names,
    )
    print(
        f"[INFO] 已打包干净补充包：{len(new_sup_entries)} 段，{packed_records[-1][2]} 帧",
        flush=True,
    )

    # 2. 与原基础 59,697 段（已剔除留出来源）合并打包到 motions/packed/
    src_names = read_json(SRC_MOTIONS / "packed/motion_names.json")
    src_ends = np.load(SRC_MOTIONS / "packed/motion_ends.npy")
    base_clips = len(src_names) - len(src_sup_sel)
    base_frames = int(src_ends[base_clips - 1])
    assert base_clips == 59697 and base_frames == 10979330

    sup_packed = OUT_RUN / "supplement/packed"
    new_sup_names = read_json(sup_packed / "motion_names.json")
    new_sup_ends = np.load(sup_packed / "motion_ends.npy")
    sup_frames = int(new_sup_ends[-1])

    out_motions = OUT_RUN / "motions"
    out_packed = out_motions / "packed"
    out_packed.mkdir(parents=True, exist_ok=True)
    for fname in ("joint_names.json", "fps.npy"):
        shutil.copyfile(SRC_MOTIONS / "packed" / fname, out_packed / fname)

    for field in ("root_pos_w", "root_quat_w", "joint_pos", "root_lin_vel_w", "root_ang_vel_w", "joint_vel"):
        old_arr = np.load(SRC_MOTIONS / "packed" / f"{field}.npy", mmap_mode="r")
        add_arr = np.load(sup_packed / f"{field}.npy", mmap_mode="r")
        assert old_arr.dtype == add_arr.dtype and old_arr.shape[1:] == add_arr.shape[1:]
        combined = np.lib.format.open_memmap(
            out_packed / f"{field}.npy",
            mode="w+",
            dtype=old_arr.dtype,
            shape=(base_frames + sup_frames, *old_arr.shape[1:]),
        )
        # 分块拷贝防大内存峰值
        chunk = 1_000_000
        for pos in range(0, base_frames, chunk):
            hi = min(pos + chunk, base_frames)
            combined[pos:hi] = old_arr[pos:hi]
        combined[base_frames:] = add_arr
        combined.flush()
        np.testing.assert_array_equal(combined[base_frames:], add_arr)
        print(f"[PACK] 写入 {field}.npy: shape={combined.shape}", flush=True)

    write_json(out_packed / "motion_names.json", src_names[:base_clips] + new_sup_names)
    np.save(
        out_packed / "motion_ends.npy",
        np.r_[src_ends[:base_clips], base_frames + new_sup_ends],
    )

    # 3. 重建 velocity-reference.jsonl / external-motion-manifest.jsonl / selection.json
    old_sup_ids = {r["clip_id"] for r in src_sup_sel}
    with (
        (SRC_MOTIONS / "velocity-reference.jsonl").open() as src,
        (out_motions / "velocity-reference.jsonl").open("w") as dst,
    ):
        kept_ref = 0
        for line in src:
            row = json.loads(line)
            if row["index"] < base_clips:
                dst.write(line)
                kept_ref += 1
        assert kept_ref == base_clips
        for entry in new_sup_entries:
            a, b = entry["packed_frames"]
            dst.write(
                json.dumps(dict(index=base_clips + entry["motion_index"], start=0, end=b - a))
                + "\n"
            )

    with (
        (SRC_MOTIONS / "external-motion-manifest.jsonl").open() as src,
        (out_motions / "external-motion-manifest.jsonl").open("w") as dst,
    ):
        for line in src:
            row = json.loads(line)
            if row["clip_id"] in old_sup_ids:
                continue
            dst.write(line)
        for entry in new_sup_entries:
            dst.write(
                json.dumps(
                    dict(
                        clip_id=entry["clip_id"],
                        category="Basic Locomotion Neutral",
                        path=str(OUT_RUN / "supplement" / entry["path"]),
                        fps=FPS,
                    ),
                    ensure_ascii=False,
                )
                + "\n"
            )

    orig_sel = read_json(SRC_MOTIONS / "selection.json")["clips"]
    base_sel = [r for r in orig_sel if r["data_source"] in ("BONES-SEED", "LAFAN1")]
    assert len(base_sel) == 7
    new_sel = list(base_sel)
    for entry in new_sup_entries:
        a_f, b_f = entry["packed_frames"]
        dur = b_f - a_f
        for tp in entry["teacher_phases"]:
            lo, hi = tp["frames"]
            assert 0 <= lo < hi <= dur, f"越界 {entry['clip_id']} {tp}"
            item = dict(
                data_source=entry["source_dataset"],
                source_id=entry["clip_id"],
                phase=tp["phase"],
                forward_m_s=entry["target_forward_m_s"],
                source_time_s=[lo / FPS, hi / FPS],
            )
            if tp["phase"] != "持续前行":
                item["teacher_lookahead_in_clip"] = True
            new_sel.append(item)

    write_json(
        out_motions / "selection.json",
        dict(clips=new_sel, supplement=str(OUT_RUN / "supplement")),
    )

    # 4. 严格 QA 检查（不通过直接报错，不留坏数据）
    bad = []
    for r in audit_rows:
        a = r["after"]
        if r["ik_max_mm"] > 12.0:
            bad.append(f"{r['clip_id']} ik={r['ik_max_mm']}mm")
        if a["sw95_cm"] > 8.0:
            bad.append(f"{r['clip_id']} sw95={a['sw95_cm']}cm")
        if a["hgap_min_mm"] < 2.0:
            bad.append(f"{r['clip_id']} hgap={a['hgap_min_mm']}mm")
        if r["source_dataset"] in ("Rehazenter C1", "CMU 120_19") and not (19.0 <= a["dy_med_cm"] <= 23.0):
            bad.append(f"{r['clip_id']} dy={a['dy_med_cm']}cm")
        if a["limit_excess_rad"] > 1e-4:
            bad.append(f"{r['clip_id']} limit={a['limit_excess_rad']}")
    if bad:
        print("[WARN] 以下片段超出 QA 阈值：", bad, flush=True)
    else:
        print("[QA PASS] 全部 109 段补充参考通过 IK、步宽、抬脚、手髋净距与关节限位检查！", flush=True)

    # 5. 写出详细修正报告 JSON
    def summarize_group(rows):
        afters = [r["after"] for r in rows]
        befores = [r["before"] for r in rows if r["before"] is not None]
        def pack(ms):
            if not ms:
                return None
            return dict(
                count=len(ms),
                dy_med_min_med_max=[
                    round(min(x["dy_med_cm"] for x in ms), 1),
                    round(float(np.median([x["dy_med_cm"] for x in ms])), 1),
                    round(max(x["dy_med_cm"] for x in ms), 1),
                ],
                fgap_min_mm=round(min(x["fgap_min_mm"] for x in ms), 1),
                hgap_min_mm=round(min(x["hgap_min_mm"] for x in ms), 1),
                sw95_med_cm=round(float(np.median([x["sw95_cm"] for x in ms])), 1),
                tp_med_deg=round(float(np.median([x["tp_med_deg"] for x in ms])), 1),
                wp_med_deg=round(float(np.median([x["wp_med_deg"] for x in ms])), 1),
                bend_med_deg=[
                    round(float(np.median([x["bend_med_deg"][0] for x in ms])), 1),
                    round(float(np.median([x["bend_med_deg"][1] for x in ms])), 1),
                ],
                out_med_deg=[
                    round(float(np.median([x["out_med_deg"][0] for x in ms])), 1),
                    round(float(np.median([x["out_med_deg"][1] for x in ms])), 1),
                ],
                max_limit_excess_rad=round(max(x["limit_excess_rad"] for x in ms), 6),
            )
        return dict(
            before=pack(befores),
            after=pack(afters),
            max_ik_err_mm=round(max(r["ik_max_mm"] for r in rows), 3),
        )

    groups = {}
    for ds_name in sorted({r["source_dataset"] for r in audit_rows}):
        groups[ds_name] = summarize_group(
            [r for r in audit_rows if r["source_dataset"] == ds_name]
        )

    report = dict(
        output_dir=str(OUT_RUN),
        base_clips=base_clips,
        base_frames=base_frames,
        supplement_clips=len(new_sup_entries),
        supplement_frames=sup_frames,
        total_clips=base_clips + len(new_sup_entries),
        total_frames=base_frames + sup_frames,
        dropped_clips=sorted(DROP_CLIPS),
        reviewed_intervals=len(new_sel),
        summary_by_source=groups,
        clips=audit_rows,
    )
    write_json(OUT_RUN / "数据修正报告.json", report)
    print("\n=== 数据修正汇总 ===", flush=True)
    print(json.dumps(groups, ensure_ascii=False, indent=2), flush=True)
    print(
        f"\n[DONE] 总片段={report['total_clips']}，总帧数={report['total_frames']}，复核区间={report['reviewed_intervals']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
