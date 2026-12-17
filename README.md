# SuperMimic

## 在 5090 上启动墙面按键仿真

在 5090 主机的桌面终端运行下面的命令。`--z` 用来设定键帽中心相对初始骨盆的高度，单位为米，向上为正，默认值为 `0.5498`。

```bash
/home/jeir/cyw/SuperMimic_ws/checkpoint_test/play_standing.sh --z 0.065
```

使用 `--z` 时，初始骨盆坐标中的 `X` 固定为 `0.4562`，`Y` 固定为 `-0.0564`。也可使用 `--target X Y Z` 输入完整坐标。以下两条命令分别设置中位和高位测试目标。

```bash
/home/jeir/cyw/SuperMimic_ws/checkpoint_test/play_standing.sh --target 0.4562 -0.17 0.065
/home/jeir/cyw/SuperMimic_ws/checkpoint_test/play_standing.sh --target 0.4562 -0.17 0.5498
```

点击 MuJoCo 窗口后，按以下顺序操作。

1. 按 `1`（真机 `F1+Y`）接管。腰部位置指令从实测角度起步，交接约 0.6 秒后用约 2 秒平滑过渡到通用站姿。等窗口显示“接管已稳定”。
2. 按 `2`（真机 `F1+X`）后，程序按键帽的离地高度选择低、中或高位示范，在约两秒内过渡到所选示范的首帧预备姿势，再通过双足平衡控制保持站姿。
3. 等窗口显示“站姿已稳定”，再按 `3`（真机 `F1+A`）触发按键。仿真从当前骨盆重新观测固定键帽。机器人按下按钮后自动收手回站，重新站稳后可再按 `3` 触发同一个按钮。

右手接触键帽并连续 40 毫秒压入至少 6 毫米时，窗口显示“墙面按钮已压下”。窗口同时显示键帽当前行程和该次动作的峰值行程。

已在仿真中验证 `Z=-0.32`、`0.065`、`0.5498` 分别可触发低、中、高位键帽并回站。低位到中位的过渡高度中，`-0.24` 和 `-0.16` 实测未达到触发条件。

## 真机部署入口的坐标输入

通用站姿 `checkpoint_test/configs/standing_neutral.npz` 取自动作库 `g1_settle_35_to_10@0-1081.npz` 的第 1066 帧。`F1+Y` 用双足支撑控制从实测姿态过渡到这帧，保持接管时的朝向。关节误差、骨盆姿态误差和关节摆幅达到判稳条件后，`F1+X` 才切换到按键示范首帧。

`checkpoint_test/motion_sequence.py` 接受 `--z Z` 或 `--target X Y Z`。`--z` 使用同样的固定 `X/Y`。启动坐标相对按站姿键（`F1+X`）那一刻的骨盆，程序在换姿前结合当时的双足位置保存固定键面，换姿后按实际站位复核可达性。

站稳后可从标准输入逐行提交完整坐标，例如 `[0.4562,-0.0564,0.065]`，也可调用 `wall_buttons.set_target(x, y, z)`。每次重新触发前提交当前站位下观测到的键面坐标。高度档发生变化时，按 `F1+X` 准备对应站姿，等站稳后再按 `F1+A`。

## 第 84,000 轮权重的真机部署准备

[部署模型](checkpoint_test/motion-10frames-round-084000/policy_motion.onnx) 由同目录的 `actor.pt` 导出为开放神经网络交换格式（ONNX），对应训练保存点 `iter-083999`。模型面向 29 轴 G1，每 20 毫秒推理一次，输入为最近十帧本体观测 `history (1, 10, 93)` 和参考动作 `goal (1, 640)`，输出 `actions (1, 29)`。观测与参考动作的归一化包含在模型内，关节顺序、标称角和动作比例已与现有控制配置核对。

在工作区根目录指定 84000 模型。下例以高位键帽复演接管、换姿、按键和回站。

```bash
model="$PWD/checkpoint_test/motion-10frames-round-084000/policy_motion.onnx"
checkpoint_test/play_standing.sh --model "$model" --z 0.5498
```

后续在 G1 主机上，使用带 NumPy、MuJoCo、ONNX Runtime 和宇树 Python 软件开发工具包的环境，将 `G1_INTERFACE` 设为连接 G1 的有线网卡名。以下入口用于只读遥控演练，启动日志应显示 `motion-10frames-round-084000/policy_motion.onnx` 和“只读遥控演练”。`--z` 在现场取键帽实测坐标，也可改用 `--target X Y Z`。

```bash
model="$PWD/checkpoint_test/motion-10frames-round-084000/policy_motion.onnx"
python checkpoint_test/motion_sequence.py --model "$model" \
  --interface "$G1_INTERFACE" \
  --buttons checkpoint_test/configs/remote_buttons.preview.json \
  --z 0.5498
```

离线核对使用两条训练存档输入，ONNX 参考执行器与同权重的 PyTorch 中央处理器（CPU）推理最大动作差为 `1.43×10⁻⁶`。与训练保存的图形处理器（GPU）输出相比，按部署动作比例换算的最大关节目标角差为 `0.000436` 弧度。

连续交互仿真中，84000 模型完成了高位 `Z=0.5498` 和中位 `Z=0.065` 的按键、回弹和回站，键帽峰值行程分别为 16.16 和 14.42 毫米。低位 `Z=-0.32` 压下后，右髋侧摆关节预估力矩达到 45.29 牛·米，触发 45 牛·米保护，回站未完成。同一低位场景用 76000 模型完成了回站。低位示范的最大骨盆倾角为 44.91°，现场高位配置的上限为 8.59°。

现场主动控制前，需要复核实际遥控映射与限值，在目标主机用 ONNX Runtime 实测完整控制周期，并完成只读演练。低位留待单独验证。本轮验证在本地仿真中完成。

## 在 5090 上启动十帧纯动作训练

使用修复编码器偏置后的代码，沿用上一轮的全量筛选动作数据和十帧观测配置，以随机种子 42 从头训练 20 万轮。

```bash
cd /home/jeir/cyw/SuperMimic_ws
work="$PWD/G1_work"
base="$work/runs/bones-seed-backpack-ground-2cm-32000"
run="$base/official-motion-only-proprio10-encoder-fix-200000"

(
  set -o pipefail
  CUDA_VISIBLE_DEVICES=0 \
  PYTHONPATH="$work:$PWD/supermimic-main/src:$PWD/mjlab_research/src" \
    "$work/.venv/Supermimic/bin/python" -u -m training.fs2_capacity paper "$run" \
      --dataset "$base/data" \
      --cache "$base/cache" \
      --max-iterations 200000 \
      --retain-actor-rounds 76000 140000 140001 150000 200000 \
    2>&1 | tee -a "$run.console.log"
)
```

训练入口会创建 `$run`，终端日志写入 `$run.console.log`。已有同名输出时，先移走旧的训练目录和日志。旧单帧权重的 `step=140000` 对应已完成 140001 轮，按键评测可用 `$run/checkpoints/round-140001/actor.pt` 做同轮对照。