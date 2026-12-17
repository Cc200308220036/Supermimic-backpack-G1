# ref-2450 潜变量 RL 中高位原地按键真机部署说明

真机独立目录：`/home/jeir/chenyiwei/Supermimic_ws/Harness-button-latent-rl`（基于真机 `Harness-button` 克隆，不改动原目录）。

## 一键同步到真机

在工作站终端执行：

```bash
cd /home/jeir/cyw/SuperMimic_ws/button_latent_rl/deploy/real_robot
bash sync_to_robot.sh               # 默认 jeir@192.168.123.88
# 或指定主机：bash sync_to_robot.sh jeir@<ROBOT_IP>
```

同步脚本会自动复制：
- 运行时与入口：`latent_runtime.py`（纯 NumPy + ONNXRuntime + MuJoCo，无 PyTorch 依赖）、`latent_button_live.py`、`run_button.sh`
- 模型与参考资产（放于 `assets/`）：`policy_ref_2450.onnx`（6 输入）、`mid_high_anchor.npz`、`mid_high_arms.npz`、`standing_neutral.npz`、`force_trigger.yaml`、`robot_limits.yaml`、`joint_rows.json`

## 真机分步验收流程

1. **纯离线自检**（无需连接机器人网口，验证 ONNX 加载、限幅与单拍耗时）：
   ```bash
   cd /home/jeir/chenyiwei/Supermimic_ws/Harness-button-latent-rl
   bash run_button.sh latent-live --offline-self-check
   ```
2. **离线回放 + 官方锁定站立只读预检**（不发控）：
   ```bash
   bash run_button.sh latent-live
   ```
3. **实时调度只读预检**（`SCHED_FIFO 32` + `taskset` 核绑定，不发控）：
   ```bash
   bash run_button.sh latent-live --realtime-preflight
   ```
4. **真机遥控执行**（务必先吊架无墙空按，核对 `arm_force.jsonl` 中空挥估算力峰值 `< 5 N`，再上软目标与实体按键）：
   ```bash
   bash run_button.sh latent-live --execute --stop-force-n 15
   ```

## 现场遥控与目标坐标说明

- 沿用 `Harness-button` 遥控确认流：`R1 + 上`（悬吊对齐）→ `R1 + A`（落地模型接入）→ `R1 + Y`（松吊带独立站稳 3 秒）→ 终端输入坐标或视觉装填 → `R1 + X`（执行按键）→ 结束按 `B` 停发。
- 目标坐标 `X Y Z`（米）为**相对锚定水平骨盆**（前、左、上为正），验证范围：`X ∈ [0.28, 0.58]`、`Y ∈ [-0.35, 0.25]`、`Z ∈ [-0.05, 0.62]`。
  - 中位标定：`0.486 -0.035 0.005`
  - 中高位示例：`0.435 -0.085 0.180`
  - 高位标定：`0.400 -0.070 0.522`
