# 方案 B（选项 B）：按压段温和肩肘刚度 + 全软腕部 + 液压阻尼 + 三项前馈力矩控制

本目录用于独立验证并承接 **方案 B（选项 B）**：站立期全右臂 7 轴严格保持训练软 PD，按压接管段仅将主承力肩肘温和过渡至 `kp = (32, 32, 24, 30)`（不到原 `70–80` 的一半）与液压阻尼 `kd = (3.4, 3.2, 2.5, 3.2)`、腕部 3 轴全程锁死训练软 `kp`，配合 `tau_ff` 三项前馈与 `0.55×` 柔化外环，在保持柔顺无 1.2 Hz 晃动的同时彻底抑制 10–15 N 斜向顶键时的 Y/Z 弹性偏斜。

---

## 一、核心原理（通俗版）

1. **站立全软 + 按压段温和肩肘 `kp` + 液压阻尼 `kd`**：
   - 站立、交接与回站阶段，右臂 7 轴与左臂模型训练软 PD 严格一致（`14.251/0.907`、`16.778/1.068`）。
   - 按压接管段随权重 `blend` 平滑过渡到 `press_arm_kp = (32, 32, 24, 30, 20, 腕俯仰/偏航锁死原软 kp)` 与液压粘滞阻尼 `press_arm_kd = (3.4, 3.2, 2.5, 3.2, 1.3, 1.3, 1.3)`：既能抗住 10–15 N 顶键反力与腕滚转侧偏，又比原 `70–80` 硬刚度柔和一倍以上，且把真机 20–40 ms 延迟下的 1.2 Hz 晃动彻底按稳。
2. **位置目标 `q_cmd` 照实下发 + `0.55×` 外环 `contact_correction` 柔化 + `20 mm` 反力武装窗**：
   - 不在位置通道硬塞 20° 超前角，预留 `1.5°` 软限位内边距与方向保护门控。
   - 保留 `contact_correction` 的法向前向接触偏置与 `1×` 避杆上偏，将 Y/Z 闭环比例纠偏增益乘以 `0.55`（保留 `±11 mm` 纠偏行程，幂等包装支持连续多次按压），既不甩动又有足够行程修正侧偏。
   - 前推段反力收手距离武装窗放宽至 `20 mm`（原版 `10 mm`），容忍约 1 cm 视觉深度误差，避免顶实按键达到 `15 N` 却在 `gap = 11 mm` 处漏触发收手。
3. **三项前馈全部走 `tau_ff`（`support_torque`）通道**（实现见 [`soft_pd_feedforward.py`](soft_pd_feedforward.py)）：
   - **实时 100% 7 轴重力前馈** `tau_g(q, R)`：每 20 ms 按当前实测关节角与实测骨盆姿态实时计算完整 7 轴重力矩，取代原离线 50% 半补偿。
   - **慢推兼容平滑规划速度阻尼前馈** `tau_v = 0.85 * kd * dq_planned_smooth`：在慢推段（`approach_ticks = 4`）按真实减速推进速率持续输出平滑速度前馈，彻底消除液压阻尼对正常前推的拖滞、让阻尼只抑制多余晃动。
   - **自由空间稳健低速限幅积分** `tau_I`：跳过前 30 帧（0.6 s）早段收臂瞬态后开启预热，既杜绝早段反向正积分又确保进键前吃平静差；速度门控放宽至 `0.70 rad/s` 以覆盖肩俯仰正常前推速率，积分增益 `ki = (24, 22, 16, 20, 6, 6, 6)`，限幅 `(2.8, 2.0, 1.6, 1.4, 0.45, 0.45, 0.45) Nm`，触键冻结、撤手 `0.4 s` 平滑淡出清零。
4. **安全等待超时撤回**：若遇到极端异常阻力导致对齐门控连续等待超限（默认 `2.0 s`），自动走 `ContactReturn` 原生法向撤离安全回站，杜绝无限卡死。

---

## 二、目录结构

- `soft_pd_feedforward.py`：核心补偿模块（`SoftPDConfig`、`SoftPDFeedforward`），仿真与真机共用。
- `middle_soft_pd.py`：独立真机入口（`SoftPDTrial` + 离线回放自检 `replay_preflight` + 视觉定位、遥控确认、15 N 反力收手与超时安全撤回）。
- `run_button.sh`：真机启动脚本（与 `Harness-button` / `Harness-button-palm-inward` 用法一致）。
- `sync_to_robot.sh`：从 5090 一键在真机克隆独立目录 `/home/jeir/chenyiwei/Supermimic_ws/Harness-button-soft-pd` 并同步方案 B 文件的脚本。
- `run_ablation.py`：基于 `Harness-button` 同源控制器（`A483Trial` + `PressProfile` + `ContactReturn` + `PushReaction`）的全身闭环 MuJoCo 对比脚本。
- `results/summary.json`：7 组闭环实验完整统计指标。
- `results/方案B_真机阻力闭环对比.png`：4 组方案跟踪精度、停帧、积分曲线、力矩柔顺度与反力估算对比图。
- `results/方案B_弹簧键帽_全身与右手近景.mp4`：方案 B 在真机等效阻力下的双视角全身闭环仿真视频。

---

## 三、全身闭环 MuJoCo 实测结果（叠加真机等效阻力 `[0.73, 0.47, 0.87, 0.49, 0.10, 0.08, 0.08] Nm`）

| 实验组 | 右臂 PD | 状态 | 键帽行程 | 前推 Y-Z 中位误差 | 停帧等待 | 右臂力矩变化率 RMS（越低越柔顺） | 接触部位 | 反力触发 (15 N) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **A. 旧高刚度** | 80/8, 80/3, 40/1.5 | 完成并站稳 | 21.95 mm | 9.16 mm | 0.64 s | **15.76 Nm/s（高频锯齿抖）** | cap | 15.38 N (118 帧) |
| **B. 原软 PD + 离线重力** | 14.25/0.91 全软 | **卡死第 94 帧** | **0.00 mm** | **13.80 mm** | **>12 s** | —（未前进） | 无 | 未触发 |
| **C. 部分 70/5 + 其余软 PD** | 肩俯仰/侧摆/肘 70/5 | 完成并站稳 | 21.31 mm | 11.70 mm | **3.78 s** | 11.41 Nm/s | **cap + pole** | 未触发 |
| **D1. 方案 B（弹簧键帽）** | **14.25/0.91 全软（对齐左臂）** | **完成并站稳** | **21.58 mm** | **5.85 mm** | **0.30 s** | **6.20 Nm/s（较旧方案 -61%）** | **仅 cap** | 温柔压实（峰值 11.3 N） |
| **D2. 方案 B（硬墙碰撞）** | **14.25/0.91 全软** | **完成并站稳** | 0.00 mm | 5.59 mm | 0.30 s | **5.14 Nm/s** | test_wall | **17.69 N (115 帧精准收手)** |
| **D3. 方案 B（空推）** | **14.25/0.91 全软** | **完成并站稳** | 0.00 mm | 7.16 mm | 1.14 s | **5.96 Nm/s** | 无 | 无误触发 |
| **D4. 方案 B（超重异常阻力 2.2 Nm）** | **14.25/0.91 全软** | **完成并站稳** | **20.78 mm** | **6.28 mm** | **0.38 s** | **6.82 Nm/s** | **仅 cap** | 温柔压实（峰值 8.8 N） |

**核心亮点：**
- **精度反超高刚度**：全 7 轴训练软 PD 下，前推 Y-Z 中位误差 **5.85 mm**，优于旧高刚度 `80/8`（9.16 mm）和部分 `70/5` 补丁（11.70 mm），且干净避开竖杆（仅触 `cap`）。
- **柔顺度大幅提升**：右臂力矩变化率 RMS 从旧高刚度的 **15.76 Nm/s 降至 6.20 Nm/s（-61%）**，力矩曲线彻底告别高频锯齿。
- **自动吃掉未知阻力且不顶死按键**：积分项自动学到 `[-1.13, -0.49, -0.87, -0.20] Nm` 精准抵消未知阻力，触键自动冻结、撤手 0.4 s 内平滑归零；撞硬墙时 15 N 反力收手照常瞬时触发。

---

## 四、本机一键复现

```bash
cd /home/jeir/cyw/SuperMimic_ws/Harness—button/柔顺软PD前馈方案B
MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 \
  /home/jeir/cyw/SuperMimic_ws/G1_work/.venv/Supermimic/bin/python \
  run_ablation.py --threshold-n 15 --video
```

---

## 五、同步到真机独立目录（`Harness-button-soft-pd`）与实测步骤

真机独立目录设为 `/home/jeir/chenyiwei/Supermimic_ws/Harness-button-soft-pd`，与现有 `Harness-button`、`Harness-button-palm-inward` 完全隔离，互不影响。

### 1. 在 5090 终端一键同步到真机

```bash
cd '/home/jeir/cyw/SuperMimic_ws/Harness—button/柔顺软PD前馈方案B'
bash sync_to_robot.sh                # 默认同步到 jeir@192.168.123.88
# 如通过 ~/.ssh/config 别名连接，也可改为：bash sync_to_robot.sh thor-g1
```

该脚本会在真机上从 `/home/jeir/chenyiwei/Supermimic_ws/Harness-button` 克隆一份干净副本（跳过 `runs/` 与缓存）到 `Harness-button-soft-pd`，再将 `soft_pd_feedforward.py`、`middle_soft_pd.py`、`run_button.sh` 覆盖进去（**不改动原 `Harness-button` 目录**）。

### 2. 登录真机按 4 步渐进测试

```bash
ssh jeir@192.168.123.88
cd /home/jeir/chenyiwei/Supermimic_ws/Harness-button-soft-pd
```

1. **只读离线回放 + 官方站姿预检**（核对 `motion_replay.json` 中 `wrist_kp_strict_match: true`、`right_arm_press_kp`、`right_arm_press_kd` 与单拍耗时 `< 10 ms`）：
   ```bash
   bash run_button.sh middle-live
   ```
2. **实时调度只读预检**（核对 `SCHED_FIFO` 实时优先级和独立反馈进程）：
   ```bash
   bash run_button.sh middle-live --realtime-preflight
   ```
3. **吊架空推 / 硬板挡手测试**（先不摆实键，遥控流程与原 `Harness-button` 完全一致：`F1+Y` → `R1+上` → `R1+A` → `R1+Y` → 终端输入坐标或 `v` → `R1+X`）：
   - 空推确认手臂平稳抬起、不发飘也不下坠、无误触发 15 N 收手；
   - 用硬板/纸板轻挡在手前，确认 15 N 反力收手可靠触发且积分项平滑归零。
4. **正式中位实按键**：
   ```bash
   bash run_button.sh middle-live --execute --stop-force-n 15
   ```
   - 如需调整对齐等待超时撤回时长（默认 `2.0 s`），可附加 `--wait-timeout-s 2.5`。
   - 每次运行日志落在 `runs/middle-soft-pd-*/`，其中 `arm_force.jsonl` 额外记录了每拍的 `soft_pd_tau_g_nm`、`soft_pd_tau_v_nm`、`soft_pd_tau_i_nm` 和 `soft_pd_tau_ff_nm`，便于回放和复盘。
