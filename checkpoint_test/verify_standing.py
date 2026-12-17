"""在已有的 G1_work 物理仿真环境中复现 F1+Y、F1+X 的连续站立。"""

import numpy as np

import motion_deploy as deploy
from motion_sequence import Phase
from standing_sim import StandingSimulation
from wall_button import mujoco


SECONDS = 60
STEPS = round(SECONDS / deploy.PERIOD)
TARGETS = (("高位", 0.5498), ("中位", 0.065), ("低位", -0.32))


def verify(sim, name, height):
    sim.reset(height)
    model, data, sequence, buttons = sim.model, sim.data, sim.sequence, sim.buttons
    foot_sites = [model.site(f"robot/{side}_foot").id for side in ("left", "right")]
    ready_step = None
    peak_tilt = np.zeros(3)  # 接管保持、切换及等待判稳、判稳后
    min_support = np.full(3, np.inf)
    wrench = np.zeros(6)
    peak_foot_travel = 0.0
    for tick in range(2 * STEPS + round(10 / deploy.PERIOD)):
        keys = buttons.enable
        if tick == 0:
            keys |= buttons.actions["takeover"]
        elif tick == STEPS:
            keys |= buttons.actions["stand"]
        sim.control(keys)

        if ready_step is None and sequence.stand_ready:
            if sequence.phase != Phase.STAND or not np.array_equal(sequence.standing.q, sim.wall.reaches[name].standing.q):
                raise RuntimeError(f"{name}站姿选择错误")
            ready_step = tick
            feet_at_ready = data.site_xpos[foot_sites, :2].copy()
        if ready_step is not None and not sequence.stand_ready:
            raise RuntimeError(f"{name}在第 {tick} 帧失去站稳状态")
        stage = 0 if tick < STEPS else 1 if ready_step is None else 2
        for _ in range(sim.substeps):
            sim.physics_step()
            tilt = np.arccos(np.clip(deploy.motion.rotation(data.qpos[3:7])[2, 2], -1.0, 1.0))
            if tilt > sim.limits.max_tilt_rad:
                raise RuntimeError(f"{name}机身倾角超过现场设置")
            peak_tilt[stage] = max(peak_tilt[stage], tilt)
            forces = np.zeros(2)
            for i, contact in enumerate(data.contact):
                a, b = contact.geom
                foot = b if a in sim.controller.ground_geoms else a if b in sim.controller.ground_geoms else None
                if foot in sim.sole_sides:
                    mujoco.mj_contactForce(model, data, i, wrench)
                    forces[sim.sole_sides[foot]] += wrench[0]
            # 初始离地高度由足底几何求得，第一控制周期内建立接触。
            if tick:
                min_support[stage] = min(min_support[stage], forces.min())
                if forces.min() < 5:
                    raise RuntimeError(f"{name}单脚法向支撑力低于 5 牛顿")
            if ready_step is not None:
                travel = np.linalg.norm(data.site_xpos[foot_sites, :2] - feet_at_ready, axis=1).max()
                peak_foot_travel = max(peak_foot_travel, travel)
        if ready_step is not None and tick - ready_step + 1 == STEPS:
            print(f"{name}：接管保持 {SECONDS} 秒，X 后 {(ready_step-STEPS)*deploy.PERIOD:.2f} 秒判稳，"
                  f"连续站稳 {SECONDS} 秒。三个阶段的最大倾角（度）{np.degrees(peak_tilt).round(2)}，"
                  f"单脚最小法向支撑力（牛顿）{min_support.round(1)}，"
                  f"判稳后足端最大水平位移 {1000*peak_foot_travel:.1f} 毫米。", flush=True)
            return
    raise RuntimeError(f"{name}未完成连续站立")


if __name__ == "__main__":
    sim = StandingSimulation()
    for name, height in TARGETS:
        verify(sim, name, height)
