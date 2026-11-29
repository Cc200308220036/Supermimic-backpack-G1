# P2 背包 G1 任务与物理验收

执行日期为 2026 年 11 月 24 日（UTC+8）。Mac 开发任务并检查源资产。RTX 5090 使用 P1 的 `Supermimic` 环境编译并执行无窗口物理验收。

## 任务组装

`SuperMimic-GenCoord-G1-Backpack` 继承上游 GenCoord G1 的训练及播放配置。注册入口接收明确的 XML 路径，仅替换此变体的 robot spec，沿用原版 G1 的 FK/追踪配置、6 个执行器配置分组、动作比例、地形和碰撞规则。物理步为 5 ms，每次策略步含 4 个物理步，策略周期为 20 ms（50 Hz）。上游仍可独立构建原版 G1。 [注册代码](../../training/backpack_task.py)

用 `g1_backpack_mjlab/xmls/g1.xml` 作为 robot entity 资产，由 mjlab 组装训练地形、执行器和传感器。机器人源 XML 的 SHA256 为 `7bd675d81fea0c66ac182d842680d6064333286ffa7625ed0c0046f7871cc935`，背包网格的 SHA256 为 `4f4d923f42a451729e59464b6f576681a39b03c3e8fe62cfdfd527050dd0f9a8`。预览场景仍是独立入口。 [原始资产清单](../../configs/robot/g1_backpack_asset_manifest.json)

以下为外部调用方式。在 `G1_work` 目录中先注册，再从 mjlab 加载配置。创建环境时由调用方提供本地参考的 `cfg.commands["motion"].motion_file`。

```python
from pathlib import Path
from mjlab.tasks.registry import load_env_cfg
from training.backpack_task import TASK_ID, register_backpack_task

register_backpack_task(Path("../g1_backpack_mjlab/xmls/g1.xml"))
cfg = load_env_cfg(TASK_ID)
```

示例 XML 相对路径适用于 5090。Mac 的资产位于 HyperplaneX 根目录下，使用路径表中的 Mac 绝对路径。 [两端路径](../../configs/paths.example.yaml)

## 复现实测

在 5090 的 `G1_work` 目录执行。脚本生成 64 帧静态参考，启动 1 个 CUDA 环境，先验证真正的 `reset` 和 `step`，再用固定初态分别探测落地、背包碰撞和动作方向。

```bash
cd /home/jeir/cyw/SuperMimic_ws/G1_work
.venv/Supermimic/bin/ruff check --no-cache training/backpack_task.py training/check_backpack.py
export TORCHINDUCTOR_COMPILE_THREADS=4
export TORCHINDUCTOR_CACHE_DIR="$PWD/runs/p2-inductor-cache"
export TRITON_CACHE_DIR="$PWD/runs/p2-triton-cache"
out="$PWD/runs/p2-recheck-$(date +%Y%m%d-%H%M%S)"
{ time env -u DISPLAY -u WAYLAND_DISPLAY MUJOCO_GL=egl \
    .venv/Supermimic/bin/python -B -u -m training.check_backpack \
    --robot-xml ../g1_backpack_mjlab/xmls/g1.xml --run-dir "$out"; } \
    > "$out.console.log" 2>&1
rc=$?
tail -28 "$out.console.log"
printf 'P2 exit %s\n' "$rc"
```

验收代码复用 P1 的静态参考生成器。夹具和原始日志保存在服务器 `G1_work/runs/`。固定版本为 SuperMimic `5fb92297ab4fe3d86629d9f0c635334791bb0d5f` 和 mjlab_research `379c55e88b1dec73f93943e524a879b2ebbf45c5`。 [验收脚本](../../training/check_backpack.py)

## 5090 验收结果

**P2 已通过。** 两次测试退出均为 0。首次运行 `p2-physics-01-20261124` 耗时 71.399 秒，含新增内核编译。最终运行 `p2-physics-02-20261124` 使用已有缓存，含环境启动和全部探测共 15.299 秒。第一次运行有一次 MuJoCo Warp 线搜索触及原版配置的 20 次上限，最终复测未重现。保留原版求解器配置。

| 检查 | 结果 |
| --- | --- |
| 模型与时序 | 带包模型 37.441142 kg，原版 33.341142 kg。MuJoCo 编译载荷为 4.1 kg，Warp 运行模型读回 4.0999999 kg。载荷固定在 `torso_link`，GPU 主惯量与 CPU 编译结果一致。重力为 −9.81 m/s²，接触和约束已启用 |
| 控制映射 | 29 个关节均为单轴铰链，动作、机器人关节和 FK 列顺序一致。逐项核对轴向、限位、armature、阻尼、摩擦、PD 增益、力矩限幅及动作比例。所有 29 个通道在相同初态执行正负动作脉冲，仿真控制值与 affine 动作处理一致，正脉冲相对负脉冲的位移差为 0.00629 至 0.04119 rad |
| 追踪及观测 | 保留原有 14 个追踪体和 pelvis 锚点。FK 与 MuJoCo 对照的位置最大绝对误差约 4.60 × 10⁻⁸ m，四元数分量最大误差约 8.93 × 10⁻⁸。注册环境 `reset` 和 `step` 成功，动作宽度 29、本体观测宽度 93、全状态宽度 71，返回观测和奖励均有限 |
| 背包碰撞 | 名义姿态下背包碰撞盒与刚性焊接的躯干碰撞代理重叠 30 mm，Warp 未在该固定接口生成自接触。其余机器人有碰撞的几何体中，最近的是头部代理，净距 27.45 mm。左右肩 roll 探测分别触发该侧肩 yaw 和肘部的背包接触，接触深度约 6.6–7.3 mm |
| 地面接触 | 从名义姿态上抬 10 cm，65 个物理步内观测到两侧共 14 个足底碰撞胶囊接触地面。第 30 步首触地，最深足底接触约 10.40 mm，仅足底接触地面，状态保持有限 |

运行时动作目标为 `nominal_offset + raw_action * action_scale - encoder_bias`，其中目标和限位以 rad 计。当前沿用上游的力矩限幅，配置中没有独立关节速度限幅，也没有动作 clip。完整逐关节数据与安装、碰撞和 FK 参数已从 5090 回传。 [控制清单](../../configs/robot/g1_backpack_control_contract.json)

证据位于 5090 的 `G1_work/runs/p2-physics-02-20261124.console.log` 和 `G1_work/runs/p2-physics-02-20261124/backpack_control_contract.json`。首次测试日志为 `G1_work/runs/p2-physics-01-20261124.console.log`。Mac 用原生 MuJoCo 编译了源资产，并对名义几何及探测姿态作了独立检查。仿真结果来自 RTX 5090 的任务场景。

## 范围和交接

固定安装处允许焊接几何重叠。当前证据覆盖名义姿态、指定手臂接触和有限时间落地。背包惯量沿用 P0 估算；任意动作下的碰撞、长期站立、部署及真机参数由后续阶段验证。

快照 `p2-20261124-v1` 包含任务、验收入口、运行时控制清单和交接文档。两端按清单核对路径、大小和 SHA256。上游仓库、源资产和 P1 环境沿用固定基线。下一阶段为 P3 BONES-SEED G1 基础运动子集准备。P2 使用本地合成夹具，正式数据和训练均尚未开始。
