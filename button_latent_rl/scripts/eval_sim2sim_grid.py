"""同一组键位、站姿与动作模型下的原生 MuJoCo 双闭环评测。"""

import argparse
import csv
from itertools import product
from pathlib import Path
import mujoco
import numpy as np
import torch
import yaml
from env.button_env_cfg import CONFIGS
from env.latent_decoder_action import joint_rows
from env.task_state import Stage, TaskState, below_fall_height
from env.wall_button_scene import TRIGGER, RELEASE, build_scene_model, standing_qpos
from env.wall_button_scene import distal_sign, hand_path_point
from force_trigger.push_reaction import PushReaction, retract_reason
from force_trigger.torque_window import TorqueIntervals
from models.export_onnx import ButtonStep, Controller


CONTROL_PERIOD_S = 0.02


class NativeTrial:
    def __init__(
        self, checkpoint, firm_stop=False, arm_friction_nm=None, arm_bias_nm=None
    ):
        self.model, _ = build_scene_model()
        m = self.model
        if firm_stop:
            m.opt.timestep = 0.001
            joint_id = m.joint("button_slide").id
            m.jnt_solref[joint_id] = [0.002, 1.0]
            m.jnt_solimp[joint_id, :3] = [0.999, 0.9999, 0.0001]
        self.substeps = round(CONTROL_PERIOD_S / m.opt.timestep)
        rows = joint_rows()
        joints = [m.joint("robot/" + r["joint_name"]) for r in rows]
        self.pos = [j.qposadr.item() for j in joints]
        self.vel = [j.dofadr.item() for j in joints]
        self.ctrl = [m.actuator(r["actuator_name"]).id for r in rows]
        np.testing.assert_array_equal(
            m.actuator_trnid[self.ctrl, 0], [j.id for j in joints]
        )
        self.scale = np.array([r["action_scale_rad"] for r in rows])
        self.offset = np.array([r["nominal_action_offset_rad"] for r in rows])
        self.arm = [
            i
            for i, r in enumerate(rows)
            if r["joint_name"].startswith("right_") and i >= 15
        ]
        assert len(self.arm) == 7
        self.arm_joints = [joints[i].id for i in self.arm]
        self.arm_dofs = [self.vel[i] for i in self.arm]
        # 仅在注入额外关节阻力时保留未改动的名义模型供反力估算器使用，模拟真实未建模摩擦。
        self.nominal_model = m
        self.arm_friction_nm = None
        if arm_friction_nm is not None:
            fric = np.asarray(arm_friction_nm, dtype=float)
            if fric.shape != (4,) or not np.isfinite(fric).all() or (fric < 0).any():
                raise ValueError("右臂库仑摩擦阻力需要 4 个非负有限值（肩三轴与肘，单位 Nm）")
            self.nominal_model, _ = build_scene_model()
            m.dof_frictionloss[self.arm_dofs[:4]] += fric
            self.arm_friction_nm = fric
        self.arm_bias_nm = None
        if arm_bias_nm is not None:
            bias = np.asarray(arm_bias_nm, dtype=float)
            if bias.shape != (4,) or not np.isfinite(bias).all():
                raise ValueError("右臂偏置负载需要 4 个有限值（肩三轴与肘，单位 Nm）")
            self.arm_bias_nm = bias
        self.feet = [m.site("robot/" + side + "_foot").id for side in ("left", "right")]
        self.hand = m.geom("robot/right_hand_collision").id
        self.distal = distal_sign(m, self.hand)
        self.cap, self.wall = m.geom("button_cap").id, m.geom("wall_geom").id
        self.slide = m.joint("button_slide").qposadr.item()
        self.torso = m.body("robot/torso_link").id
        self.pose = standing_qpos(m, self.pos)
        self.normal = np.array([1.0, 0.0, 0.0])
        self.robot = [m.geom(i).name.startswith("robot/") for i in range(m.ngeom)]
        self.side = [
            next(
                (
                    j
                    for j, k in enumerate(("left", "right"))
                    if m.geom(i).name.startswith("robot/" + k + "_foot")
                ),
                -1,
            )
            for i in range(m.ngeom)
        ]
        self.ground = m.geom_type == mujoco.mjtGeom.mjGEOM_PLANE
        self.policy = Controller(ButtonStep(checkpoint))
        self.cfg = yaml.safe_load((CONFIGS / "force_trigger.yaml").read_text())
        self.limits = yaml.safe_load((CONFIGS / "robot_limits.yaml").read_text())
        self.wrench = np.empty(6)

    def sensor(self, d):
        R = d.xmat[self.model.body("robot/pelvis").id].reshape(3, 3)
        return np.r_[
            -R[2], d.qvel[3:6], d.qpos[self.pos] - self.offset, d.qvel[self.vel]
        ], R

    def hand_front(self, d):
        axis = d.geom_xmat[self.hand].reshape(3, 3)[:, 2]
        radius, half = self.model.geom_size[self.hand, :2]
        if self.policy.arms is not None:
            return hand_path_point(
                d.geom_xpos[self.hand], axis, self.normal, radius, half, self.distal
            )
        return (
            d.geom_xpos[self.hand]
            + np.sign(self.normal @ axis) * half * axis
            + radius * self.normal
        )

    def contacts(self, d):
        values = np.zeros(5)
        for i in range(d.ncon):
            a, b = d.contact.geom[i]
            mujoco.mj_contactForce(self.model, d, i, self.wrench)
            f = self.wrench[0]
            if (a == self.hand and b == self.cap) or (b == self.hand and a == self.cap):
                values[0] += f
            elif (a in (self.wall, self.cap) and self.robot[b]) or (
                b in (self.wall, self.cap) and self.robot[a]
            ):
                values[1] += f
            else:
                geom = b if self.ground[a] else a if self.ground[b] else -1
                if geom >= 0 and self.robot[geom]:
                    if self.side[geom] >= 0:
                        values[2 + self.side[geom]] += f
                    elif geom != self.hand:
                        values[4] += f
        return values

    def arm_geometry(self, data, origin, local):
        if self.policy.arms is None:
            return None
        hand = self.hand_front(data)
        rows = np.cross(
            data.xaxis[self.arm_joints], hand - data.xanchor[self.arm_joints]
        )
        return tuple(
            torch.tensor(x, dtype=torch.float32)[None]
            for x in (
                local @ (hand - origin),
                rows @ local.T,
                local @ (data.geom_xpos[self.hand] - origin),
                data.qfrc_bias[self.vel[15:]],
            )
        )

    def start_scene(self, point):
        m = self.model
        d = mujoco.MjData(m)
        d.qpos[:] = self.pose
        d.ctrl[self.ctrl] = self.pose[self.pos]
        target = np.asarray(point)
        face = self.pose[:3] + target
        for name, p in (
            ("wall_frame", [face[0] + 0.105, face[1], 0.90]),
            ("button_frame", face),
        ):
            idx = m.body(name).mocapid.item()
            d.mocap_pos[idx] = p
            d.mocap_quat[idx] = [1, 0, 0, 0]
        mujoco.mj_forward(m, d)
        return d, face

    def run(self, point, mode, on_frame=None):
        d, face = self.start_scene(point)
        return self.press(d, point, face, np.eye(3), mode, on_frame)

    def press(self, d, point, face, local, mode, on_frame=None):
        """从当前物理状态按固定世界键位，local 将世界向量转入起按朝向。"""
        m = self.model
        target = np.asarray(point)
        origin = d.qpos[:3].copy()
        feet0 = d.site_xpos[self.feet].copy()
        idle = self.hand_front(d)
        self.policy.reset(*self.sensor(d), local @ (idle - origin), local @ self.normal)
        task = TaskState(1, "cpu")
        estimate = PushReaction(
            self.nominal_model, self.pos, self.vel, self.hand, self.feet, self.arm
        )
        windows = TorqueIntervals()
        truth_time = trigger_time = force_at_trigger = gap_at_trigger = None
        reason = None
        run_length = 0
        max_drift = max_wall = max_stroke = max_tilt = 0.0
        min_pelvis_height = float(d.qpos[2])
        peak_tau = np.zeros(29)
        end = "timeout"
        for tick in range(500 if self.policy.arms is not None else 300):
            st = Stage(task.stage.item())
            feet = d.site_xpos[self.feet]
            pelvis_est = feet0.mean(0) - (feet - d.qpos[:3]).mean(0)
            sensor, R = self.sensor(d)
            yaw = np.arctan2(R[1, 0], R[0, 0])
            c, s = np.cos(yaw), np.sin(yaw)
            to_local = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
            goal = np.r_[
                target,
                to_local @ (face - pelvis_est),
                (to_local @ -self.normal)[:2],
                np.eye(4)[st],
                task.age.item() / 300,
                st >= Stage.RETRACT,
                (0.085, 0, 0.10, 0)[st],
            ]
            geometry = self.arm_geometry(d, origin, local)
            command, ready = self.policy.joint_targets(
                sensor, goal, R, task.stage, task.age, geometry
            )
            d.ctrl[self.ctrl] = command
            if self.arm_bias_nm is not None:
                ramp = min(1.0, (tick * CONTROL_PERIOD_S) / 0.4)
                d.qfrc_applied[self.arm_dofs[:4]] = ramp * self.arm_bias_nm
            forces = np.zeros(5)
            pressed_tick = True
            samples = []
            for sub in range(self.substeps):
                mujoco.mj_step(m, d)
                min_pelvis_height = min(min_pelvis_height, d.qpos[2])
                loads = self.contacts(d)
                forces = np.maximum(forces, loads)
                stroke = float(d.qpos[self.slide])
                valid = loads[0] > 0.5 and stroke >= TRIGGER
                pressed_tick &= valid
                run_length = run_length + 1 if valid else 0
                index = self.substeps * tick + sub + 1
                if run_length == round(0.040 / m.opt.timestep) and truth_time is None:
                    truth_time = index * m.opt.timestep
                max_stroke = max(max_stroke, stroke)
                tau = d.actuator_force[self.ctrl]
                peak_tau = np.maximum(peak_tau, np.abs(tau))
                if (sub + 1) % (self.substeps // 4) == 0:
                    sample_id = 4 * tick + (sub + 1) // (self.substeps // 4)
                    samples.append(
                        (sample_id * 5_000_000, 1, sample_id, *tau[self.arm])
                    )
            mujoco.mj_forward(m, d)
            _, R = self.sensor(d)
            hand = self.hand_front(d)
            delta = face - hand
            gap = float(delta @ self.normal)
            idle_err = np.linalg.norm(hand - idle)
            drift = np.linalg.norm(
                d.site_xpos[self.feet, :2] - feet0[:, :2], axis=1
            ).max()
            max_drift = max(max_drift, drift)
            max_wall = max(max_wall, forces[1])
            tilt = np.rad2deg(np.arccos(np.clip(R[2, 2], -1, 1)))
            max_tilt = max(max_tilt, tilt)
            stable = (
                tilt < 6 and np.linalg.norm(d.qvel[:2]) < 0.08 and min(loads[2:4]) > 1
            )
            force = force_gap = None
            decision = None
            if mode == "force":
                interval = windows.read(samples[-1][0], 1, samples)
                force = estimate.estimate(
                    d.qpos[self.pos],
                    d.qvel[self.vel],
                    d.qpos[3:7],
                    d.qvel[3:6],
                    interval,
                    self.normal,
                )
                force_gap = float(
                    (face - feet0.mean(0)) @ self.normal
                    - estimate.hand_front_x(self.normal)
                )
                decision = retract_reason(
                    st,
                    (task.age.item() + 1) * CONTROL_PERIOD_S,
                    force,
                    force_gap,
                    self.cfg,
                )

            def one(v):
                return torch.as_tensor([v])

            trigger, settled = task.advance(
                one(np.linalg.norm(delta - 0.085 * self.normal)),
                one(gap),
                one(idle_err),
                None if mode == "force" else one(stroke),
                None if mode == "force" else one(bool(pressed_tick)),
                one(bool(stable)),
                one(forces[1]),
                force_return=one(decision is not None) if mode == "force" else None,
                trajectory_ready=ready,
            )
            if trigger.item():
                reason = decision if mode == "force" else "travel"
                trigger_time = (tick + 1) * CONTROL_PERIOD_S
                force_at_trigger, gap_at_trigger = force, force_gap
            if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
                raise FloatingPointError((point, mode, tick))
            if on_frame is not None:
                on_frame(
                    d,
                    (tick + 1) * CONTROL_PERIOD_S,
                    Stage(task.stage.item()),
                    force,
                    max_drift,
                    truth_time,
                    trigger_time,
                    reason,
                )
            if below_fall_height(d.qpos[2], target[2], self.limits) or min(
                R[2, 2], d.xmat[self.torso, 8]
            ) < np.cos(np.deg2rad(35)):
                end = "fall"
            elif forces[1] > self.limits["wall_impact_n"] or task.wall_ticks.item() > 5:
                end = "wall"
            elif drift > self.limits["foot_displacement_m"]:
                end = "feet"
            elif forces[4] > 1:
                end = "body_ground"
            elif settled.item():
                end = "settled"
            else:
                continue
            break
        if self.arm_bias_nm is not None:
            d.qfrc_applied[self.arm_dofs[:4]] = 0.0
        # 无信号模式下的行程、回弹仅参与事后判分。
        confirmed = truth_time is not None
        released = stroke <= RELEASE
        return dict(
            x_m=point[0],
            y_m=point[1],
            z_m=point[2],
            mode=mode,
            trigger=reason,
            trigger_s=trigger_time,
            physical_press_s=truth_time,
            physical_press=confirmed,
            force_n_at_trigger=force_at_trigger,
            estimated_gap_m_at_trigger=gap_at_trigger,
            end=end,
            end_s=(tick + 1) * CONTROL_PERIOD_S,
            end_stage=Stage(task.stage.item()).name,
            cap_released=bool(released),
            success=bool(
                confirmed
                and released
                and end == "settled"
                and reason in ("travel", "force")
            ),
            max_stroke_mm=1000 * max_stroke,
            wall_hit=bool(max_wall > 1),
            max_bad_contact_n=max_wall,
            max_foot_mm=float(1000 * max_drift),
            max_pelvis_tilt_deg=max_tilt,
            min_pelvis_height_m=min_pelvis_height,
            max_leg_waist_nm=peak_tau[:15].max(),
            max_arm_nm=peak_tau[[15, 16, 17, 18, 22, 23, 24, 25]].max(),
            max_wrist_nm=peak_tau[[19, 20, 21, 26, 27, 28]].max(),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--firm-stop",
        action="store_true",
        help="以 1 毫秒物理步和更硬的键帽限位复核越程",
    )
    args = p.parse_args()
    torch.set_num_threads(1)
    trial = NativeTrial(args.checkpoint, args.firm_stop)
    args.output.mkdir(exist_ok=True, parents=True)
    axes = [
        np.linspace(a, b, n).tolist()
        for a, b, n in ((0.28, 0.58, 4), (-0.35, 0.25, 5), (-0.35, 0.60, 7))
    ]
    with (args.output / "grid.csv").open("x", newline="") as stream:
        writer = None
        for i, point in enumerate(product(*axes)):
            for mode in ("travel", "force"):
                row = trial.run(point, mode)
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
            stream.flush()
            if (i + 1) % 10 == 0:
                print(i + 1, flush=True)
    result = dict(
        iteration=trial.policy.step.iteration,
        axes_m=axes,
        yaw_deg=0,
        normal=trial.normal.tolist(),
        period_s=CONTROL_PERIOD_S,
        timestep_s=trial.model.opt.timestep,
        firm_stop=args.firm_stop,
        force=trial.cfg,
        mujoco=mujoco.__version__,
    )
    from scripts.grid_report import report

    report(args.output, result)
