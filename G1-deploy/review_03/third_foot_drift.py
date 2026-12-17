"""在同一 MuJoCo 场景离线比较静态参考和模型轮次。"""

import argparse
import csv
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from review_02.standby_sim2sim import run
from standing_handover_fixed import robot_standing as robot


ROOT = Path(__file__).resolve().parents[2]
AXES = "xyz"


class FootTrace:
    def __init__(self, round_number, back_mm):
        self.round_number = round_number
        self.back_mm = back_mm
        self.rows = []
        self.joint_rows = []
        self.contact_rows = []
        self.contact_distance = np.zeros(2)
        self.translation = np.zeros((2, 2))
        self.rotation = np.zeros((2, 2))
        self.rate_limited = np.zeros(29, dtype=bool)
        self.rows_skipped = 0
        self.sample = 0

    def start(self, controller, data, feet, sequence, state, base, original, back_mm):
        self.c = controller
        self.feet = feet
        self.sequence = sequence
        self.start_time = data.time
        self.initial_sites = data.site_xpos[feet].copy()
        self.model = model = controller.model
        self.foot_bodies = model.site_bodyid[feet]
        self.ankle = robot.NAMES.index("left_ankle_pitch_joint")
        self.waist = robot.WAIST_TILT_JOINTS
        self.package = package = sequence.plan.package
        self.sample_ratio = round(package.dt / model.opt.timestep)
        self.trace_model = dict(
            engine=mujoco.__version__, step_s=model.opt.timestep, controller_step_s=package.dt,
            mass_kg=model.body_subtreemass[controller.anchor],
            solver=str(model.opt.solver), integrator=str(model.opt.integrator),
            cone=str(model.opt.cone), iterations=model.opt.iterations,
            ls_iterations=model.opt.ls_iterations, impratio=model.opt.impratio,
            gravity_m_s2=model.opt.gravity.tolist(),
            ground=[self.geom_parameters(g) for g in sorted(controller.ground_geoms)],
            feet=[[self.geom_parameters(g) for g in sorted(group)] for group in controller.foot_geoms],
            deterministic_initialization=True, random_draws=0,
        )
        self.local_points = []
        for side, group in enumerate(controller.foot_geoms):
            ids = sorted(group)
            assert all(model.geom_bodyid[i] == self.foot_bodies[side] for i in ids)
            assert all(model.geom_type[i] == mujoco.mjtGeom.mjGEOM_CAPSULE for i in ids)
            assert all(model.body_weldid[model.geom_bodyid[i]] == 0 for i in controller.ground_geoms)
            positions = model.geom_pos[ids]
            axes = Rotation.from_quat(model.geom_quat[ids], scalar_first=True).as_matrix()[:, :, 2]
            extents = np.abs(axes[:, 0]) * model.geom_size[ids, 1] + model.geom_size[ids, 0]
            start, end = np.min(positions[:, 0] - extents), np.max(positions[:, 0] + extents)
            site = model.site_pos[feet[side]]
            self.local_points.append(np.array([[start, site[1], site[2]], [end, site[1], site[2]]]))

        reference = sequence.plan.reference.q
        heading = base[:2, 0] / np.linalg.norm(base[:2, 0])
        shift = np.r_[-back_mm * heading / 1000, 0.0]
        residuals = []
        for side, indices in enumerate(package.geometry.index):
            before_pos, before_rot = package.geometry._foot_pose(side, state[indices, 0], base)
            ref_pos, ref_rot = package.geometry._foot_pose(side, reference[indices], base)
            residuals.append(dict(
                position_mm=float(np.linalg.norm(ref_pos + shift - before_pos) * 1000),
                rotation_deg=float(np.rad2deg(Rotation.from_matrix(before_rot.T @ ref_rot).magnitude())),
            ))
        np.testing.assert_array_less(package.soft_limits[:, 0] - 1e-8, reference)
        np.testing.assert_array_less(reference, package.soft_limits[:, 1] + 1e-8)
        with np.load(ROOT / "checkpoint_test/configs/standing_neutral.npz", allow_pickle=False) as neutral:
            np.testing.assert_array_equal(neutral["joint_names"], robot.NAMES)
            neutral_diff = np.abs(reference - neutral["joint_pos"])
        self.initial = dict(
            initial_qpos=data.qpos.tolist(), initial_qvel=data.qvel.tolist(),
            reference_joint_rad=reference.tolist(), reference_foot_residuals=residuals,
            reference_max_joint_change_rad=float(np.abs(reference - state[:, 0]).max()),
            reference_max_diff_from_one_training_stand_rad=float(neutral_diff.max()),
            reference_max_diff_joint=robot.NAMES[int(neutral_diff.argmax())],
        )

        rate_limit = sequence.plan._limit_position
        def record_rate_limit(command):
            requested = command[:, 0].copy()
            result = rate_limit(command)
            self.rate_limited = np.abs(result[:, 0] - requested) > 1e-9
            return result
        sequence.plan._limit_position = record_rate_limit
        self.record(data, original, np.zeros(2), [[], []], np.zeros(2), np.zeros(2))

    def geom_parameters(self, i):
        m = self.model
        return dict(name=m.geom(i).name, friction=m.geom_friction[i].tolist(),
                    solref=m.geom_solref[i].tolist(), solimp=m.geom_solimp[i].tolist(),
                    condim=int(m.geom_condim[i]), margin=float(m.geom_margin[i]),
                    gap=float(m.geom_gap[i]), priority=int(m.geom_priority[i]),
                    solmix=float(m.geom_solmix[i]))

    def step(self, data, target, contacts, forces):
        self.sample += 1
        keep = self.sample % self.sample_ratio == 1
        grouped = [[], []]
        for side, index, force in contacts:
            grouped[side].append((index, force))
        points = [[], []]
        slip = np.zeros(2)
        tangent_force = np.zeros(2)
        velocity = np.empty(6)
        for side, items in enumerate(grouped):
            if not items:
                self.rows_skipped += 1
                continue
            site = self.feet[side]
            center = data.site_xpos[site]
            mujoco.mj_objectVelocity(self.model, data, mujoco.mjtObj.mjOBJ_SITE, site, velocity, 0)
            if self.sample == 1:
                jac = np.zeros((3, self.model.nv))
                mujoco.mj_jacSite(self.model, data, jac, None, site)
                np.testing.assert_allclose(jac @ data.qvel, velocity[3:], atol=1e-9, rtol=0)
            indices = [i for i, _ in items]
            positions = np.array([data.contact[i].pos.copy() for i in indices])
            frames = np.array([data.contact[i].frame.reshape(3, 3).copy() for i in indices])
            values = np.array([force for _, force in items])
            weights = values[:, 0] / values[:, 0].sum()
            angular = np.cross(velocity[:3], positions - center)
            material_v = velocity[3:] + angular
            # 地面是固定刚体。去除各点沿接触法线的速度，得到相对地面的切向速度。
            normal = frames[:, 0]
            tangent = material_v - np.sum(material_v * normal, axis=1)[:, None] * normal
            speed = np.linalg.norm(tangent, axis=1)
            slip[side] = weights @ speed
            tangential_world = np.einsum("ni,nij->nj", values[:, 1:], frames[:, 1:])
            for j, index in enumerate(indices):
                if int(data.contact[index].geom[1]) in self.c.ground_geoms:
                    tangential_world[j] *= -1
            tangent_force[side] = np.linalg.norm(tangential_world.sum(axis=0))
            dt = self.model.opt.timestep
            self.contact_distance[side] += slip[side] * dt
            self.translation[side] += (weights @ material_v[:, :2]) * dt
            self.rotation[side] -= (weights @ angular[:, :2]) * dt
            if keep:
                points[side] = list(zip(indices, positions, values, tangent, tangential_world, strict=True))
        if keep:
            self.record(data, target, forces, points, slip, tangent_force)

    def record(self, data, target, forces, points, slip, tangent_force):
        plan = self.sequence.plan
        elapsed = round(data.time - self.start_time, 9)
        sample = self.sample
        feet_now = data.site_xpos[self.feet].copy()
        dxy = feet_now[:, :2] - self.initial_sites[:, :2]
        relative = dxy[0] - dxy[1]
        feet_euler = Rotation.from_matrix(data.site_xmat[self.feet].reshape(2, 3, 3)).as_euler("xyz", degrees=True)
        base_angle = Rotation.from_quat(data.qpos[3:7], scalar_first=True).as_euler("xyz", degrees=True)
        q = data.qpos[self.c.qpos]
        raw_action = plan.control.previous_action.copy()
        raw_position = plan.control.offset + plan.control.scale * raw_action
        soft = (raw_position < self.package.soft_limits[:, 0]) | (raw_position > self.package.soft_limits[:, 1])
        inferred = plan.control.history and self.sequence.restore_started_ns is None
        waist_mix = robot.smoothstep((self.sequence.step - self.package.transfer_steps) / self.package.transfer_steps)
        waist_requested = (1 - waist_mix) * plan.original[self.waist, 2] + waist_mix * self.package.kp[self.waist]
        waist_reduced = bool(waist_mix > 0 and np.any(target[self.waist, 2] < waist_requested - 1e-9))
        if sample <= 1:
            stage = "首帧"
        elif self.sequence.restore_started_ns is not None:
            stage = "原指令恢复"
        elif self.sequence.step <= self.package.transfer_steps:
            stage = "其他关节交接"
        elif self.sequence.phase.startswith("连续交接"):
            stage = "腰部交接"
        else:
            stage = "固定参考"
        row = dict(
            model_round=self.round_number, pelvis_back_mm=self.back_mm, sim_sample=sample, time_s=elapsed, phase=stage,
            relative_foot_mm=float(1000 * np.linalg.norm(relative)),
            relative_dx_mm=float(1000 * relative[0]), relative_dy_mm=float(1000 * relative[1]),
            left_ankle_q_rad=q[self.ankle], left_ankle_target_rad=target[self.ankle, 0],
            left_ankle_raw_action=raw_action[self.ankle],
            left_ankle_actuator_nm=data.actuator_force[self.c.ctrl[self.ankle]],
            max_actuator_nm=float(np.abs(data.actuator_force[self.c.ctrl]).max()),
            max_torque_fraction=float(np.max(np.abs(data.actuator_force[self.c.ctrl]) /
                                             self.package.torque_limits[:, 1])),
            max_joint_target_error_rad=float(np.abs(target[:, 0] - q).max()),
            soft_clip_joints=int(soft.sum()) if inferred else 0, rate_clip_joints=int(self.rate_limited.sum()),
            waist_torque_reduced=int(waist_reduced), gains_ready=int(plan.training_gains),
        )
        for axis, value in zip(AXES, data.subtree_com[self.c.anchor], strict=True):
            row[f"com_{axis}_m"] = value
        for name, value in zip(("roll", "pitch", "yaw"), base_angle, strict=True):
            row[f"pelvis_{name}_deg"] = value
        for side, label in enumerate(("left", "right")):
            body = self.foot_bodies[side]
            matrix = data.xmat[body].reshape(3, 3)
            heel, toe = self.local_points[side] @ matrix.T + data.xpos[body]
            for key, point in (("site", feet_now[side]), ("heel", heel), ("toe", toe)):
                for axis, value in zip(AXES, point, strict=True):
                    row[f"{label}_{key}_{axis}_m"] = value
            for name, value in zip(("roll", "pitch", "yaw"), feet_euler[side], strict=True):
                row[f"{label}_{name}_deg"] = value
            for axis, displacement, translation, rotation in zip("xy", dxy[side], self.translation[side],
                                                                 self.rotation[side], strict=True):
                row[f"{label}_drift_{axis}_mm"] = displacement * 1000
                row[f"{label}_contact_translation_{axis}_mm"] = translation * 1000
                row[f"{label}_rotation_translation_{axis}_mm"] = rotation * 1000
            row[f"{label}_normal_n"] = forces[side]
            row[f"{label}_tangent_force_n"] = tangent_force[side]
            row[f"{label}_slip_mm_s"] = slip[side] * 1000
            row[f"{label}_slip_path_mm"] = self.contact_distance[side] * 1000
            row[f"{label}_loaded_contacts"] = len(points[side])
            for index, pos, force, tangent, tangent_world in points[side]:
                contact = data.contact[index]
                a, b = contact.geom
                self.contact_rows.append(
                    [self.round_number, self.back_mm, sample, elapsed, side, a, b,
                     *pos, force[0], *tangent, *tangent_world, contact.friction[0], contact.friction[1]]
                )
        self.rows.append(row)
        self.joint_rows.append(np.column_stack(
            (q, target[:, 0], raw_action, data.actuator_force[self.c.ctrl], plan.reference.q, self.rate_limited)
        ))

    def summarize(self):
        return {
            **self.initial,
            "parameters": self.trace_model,
            "recorded_control_samples": len(self.rows),
            "unloaded_foot_steps": self.rows_skipped,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--model-round", type=int, choices=(76000, 84000))
    parser.add_argument("--pelvis-back-mm", type=int, choices=(0, 40))
    parser.add_argument("--foot-friction", type=float)
    args = parser.parse_args()
    if args.foot_friction is not None and not 0.3 <= args.foot_friction <= 1.2:
        parser.error("离线足底滑动摩擦系数应在训练配置记录的 0.3 至 1.2 范围内")
    args.output.mkdir(parents=True, exist_ok=True)
    rounds = (args.model_round,) if args.model_round else (76000, 84000)
    distances = (args.pelvis_back_mm,) if args.pelvis_back_mm is not None else (0, 40)
    rows, raw_joint, sample_keys, raw_contacts, summaries = [], [], [], [], []
    for number, back in ((n, distance) for n in rounds for distance in distances):
        model_path = (
            robot.DEFAULT_MODEL if number == 76000
            else ROOT / "checkpoint_test/motion-10frames-round-084000/policy_motion.onnx"
        )
        trace = FootTrace(number, back)
        result = run(model_path=model_path, pelvis_back_mm=back, diagnostics=trace,
                     foot_friction=args.foot_friction)
        summaries.append(dict(model_round=number, pelvis_back_mm=back,
                              foot_friction_override=args.foot_friction, **result, **trace.summarize()))
        rows.extend(trace.rows)
        raw_joint.extend(trace.joint_rows)
        sample_keys.extend([(number, back, row["sim_sample"], row["time_s"]) for row in trace.rows])
        raw_contacts.extend(trace.contact_rows)
        print(number, back, result["result"], result["longest_stable_s"], flush=True)
    with (args.output / "foot_drift_timeseries.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(
        args.output / "standby_ablation_samples.npz",
        joint_names=robot.NAMES, sample_columns=["model_round", "pelvis_back_mm", "sim_sample", "time_s"],
        joint_fields=["measured_rad", "command_rad", "raw_action", "actuator_nm", "reference_rad", "rate_limited"],
        sample_keys=sample_keys, joint_values=raw_joint,
        contact_fields=["model_round", "pelvis_back_mm", "sim_sample", "time_s", "foot_side", "geom1", "geom2",
                        "x_m", "y_m", "z_m", "normal_n", "tangent_vx_m_s", "tangent_vy_m_s", "tangent_vz_m_s",
                        "tangent_fx_n", "tangent_fy_n", "tangent_fz_n", "friction_1", "friction_2"],
        contact_values=raw_contacts,
    )
    (args.output / "standby_ablation_results.json").write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
