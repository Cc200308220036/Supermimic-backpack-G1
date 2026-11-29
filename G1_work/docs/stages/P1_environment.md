# P1 Linux RTX 5090 训练环境验收

执行日期：2026 年 11 月 24 日（UTC+8）。执行主机：`jeir-MS-7E70`。Mac 维护验收脚本和交接记录。工作根目录为 `/home/jeir/cyw/SuperMimic_ws`，基线快照为 `p0-20261124-v1`。

## 只读检查与环境选择

先从非交互 SSH shell 检查 PATH、系统 Python、GPU、现有环境管理器和两个仓库。Miniforge `~/miniforge3/bin/conda env list` 列出 base、RoboDojo 和两个外部前缀。已有 `~/.local/bin/uv` 0.13.7，`uv python list --only-installed` 发现系统 3.12.3 和 uv 管理的 3.10、3.11。再查找家目录八层内的 `pyvenv.cfg`、`conda-meta`，对可执行环境的 Python 用 `-I -B` 和 `importlib.metadata` 读取已安装版本。查到的解释器为 Python 3.10、3.11 和 Miniforge base 3.14，没有符合上游 `>=3.13,<3.14` 的候选。已有 MuJoCo 3.11.0、PyTorch 2.7.0+cu128 / 2.10.0+cu128 / 2.13.0、Warp 1.11.0 / 1.18.0 等分布在其他项目环境中。

复用主机的 uv、NVIDIA 驱动、C/C++ 编译器及系统库，在 `G1_work/.venv/Supermimic` 建立独立的 Python 3.13 环境。优先采用 SuperMimic 仓库自带的联合 lockfile，它已经把相邻 mjlab 声明为 editable 依赖。锁定安装无需修改系统 Python、CUDA、驱动或其他项目环境。

| 项目 | 实测值 |
| --- | --- |
| OS | Ubuntu 24.04.4 LTS，Linux 7.0.0-42-generic，x86_64 |
| GPU | NVIDIA GeForce RTX 5090，SM 12.0，`nvidia-smi` 报告 32607 MiB |
| NVIDIA 驱动 | 580.178.04，`nvidia-smi` 的 CUDA 版本栏为 13.0 |
| 系统 CUDA Toolkit / GCC | `/usr/local/cuda/bin/nvcc` 12.9.86，GCC 13.3.0 |
| Python / uv | CPython 3.13.18，uv 0.13.7 |
| Python 入口 | `/home/jeir/cyw/SuperMimic_ws/G1_work/.venv/Supermimic/bin/python` |
| PyTorch / Triton | `torch.__version__ = 2.15.0+cu132`，`torch.version.cuda = 13.2`，Triton 3.9.0 |
| MuJoCo / Warp | `mujoco-core` 4.0.1，`mujoco-warp` 4.0.1，`warp-lang` 1.19.0。Warp 启动报告 Toolkit 13.4、Driver API 13.0，CUDA 内存池已启用 |
| W&B | 0.24.2 |
| mjlab | 1.6.0，`mjlab_research/src/mjlab/__init__.py`，commit `379c55e88b1dec73f93943e524a879b2ebbf45c5` |
| SuperMimic | 0.1.0，`supermimic-main/src/supermimic/__init__.py`，commit `5fb92297ab4fe3d86629d9f0c635334791bb0d5f` |

两个官方仓库的 `main` 工作树均干净，origin 分别为官方 HybridRobotics 的 `supermimic.git` 与 `mjlab_research.git`。其余模块从专用环境的 `lib/python3.13/site-packages/` 导入，完整路径见运行日志。实际安装的 129 个包见 [环境清单](../../configs/environment/linux_5090_packages.txt)。

## 复现命令

下列命令在 5090 执行。先用 `nvidia-smi`、`/usr/local/cuda/bin/nvcc --version`、`gcc --version` 核对机器，再检查分支、commit、origin 和锁定文件。

```bash
cd /home/jeir/cyw/SuperMimic_ws
for repo in supermimic-main mjlab_research; do
    git -C "$repo" status --short --branch
    git -C "$repo" rev-parse HEAD
    git -C "$repo" config --get remote.origin.url
done
sha256sum supermimic-main/uv.lock mjlab_research/uv.lock
```

| 锁定文件 | SHA256 | 用途 |
| --- | --- | --- |
| `supermimic-main/uv.lock` | `3621f95eedb4328adbe1a2481e0cd5ef2e744bca61d31f6d285aa5e0e28de2f2` | 实际安装，包含配套 mjlab |
| `mjlab_research/uv.lock` | `d8e5209f9218ea13e04f6b471cc28de055f86cd0e728b33f8c1afb963285e015` | 记录配套仓库基线 |

首次安装命令如下。创建环境退出 0，耗时 6.685 秒。锁定同步退出 0，耗时 314.143 秒，安装 129 个包。`uv pip check` 退出 0。

```bash
cd /home/jeir/cyw/SuperMimic_ws
UV="$HOME/.local/bin/uv"
export UV_PROJECT_ENVIRONMENT="$PWD/G1_work/.venv/Supermimic"
P="$UV_PROJECT_ENVIRONMENT/bin/python"
mkdir -p G1_work/runs/p1-install-20261124
set -o pipefail
{ time "$UV" venv --python 3.13 "$UV_PROJECT_ENVIRONMENT"; } 2>&1 |
    tee G1_work/runs/p1-install-20261124/venv.log
cd supermimic-main
{ time "$UV" sync --locked --no-dev --python "$P"; } 2>&1 |
    tee ../G1_work/runs/p1-install-20261124/sync-locked.log
cd ..
"$UV" pip check --python "$P"
"$UV" pip freeze --python "$P"
```

后续使用时从工作根目录执行 `source G1_work/.venv/Supermimic/bin/activate`，或直接使用上述解释器。安装日志位于服务器 `G1_work/runs/p1-install-20261124/`。

## 无窗口验收入口

[验收脚本](../../training/check_environment.py) 用两个 Warp 世界模拟球体落地和复位，随后用原版 G1 复现上游的采样、回放、世界模型、策略 BPTT、Critic、日志和保存路径。脚本从原版 G1 初始姿态生成 64 帧静态夹具，运行 4 个环境、9 个迭代，GenCoord + 本体观测 + 10 帧历史。世界模型与策略 batch 都为 4，分别使用 3 帧窗口和 2 步想象。夹具只用于触发真实训练入口的编译与更新。

```bash
cd /home/jeir/cyw/SuperMimic_ws
P="$PWD/G1_work/.venv/Supermimic/bin/python"
out="$PWD/G1_work/runs/p1-recheck-$(date +%Y%m%d-%H%M%S)"
env -u DISPLAY -u WAYLAND_DISPLAY -u WANDB_API_KEY TORCHINDUCTOR_COMPILE_THREADS=4 \
    "$P" -I -B -u G1_work/training/check_environment.py --run-dir "$out" \
    > "$out.console.log" 2>&1 &
probe_pid=$!
nvidia-smi --query-compute-apps=pid,used_gpu_memory --format=csv,noheader,nounits \
    -lms 200 > "$out.gpu.csv" &
sampler_pid=$!
wait "$probe_pid"; probe_exit=$?
kill "$sampler_pid"
wait "$sampler_pid" 2>/dev/null
awk -F, -v pid="$probe_pid" \
    '$1 == pid && $2 > peak {peak = $2} END {print "Sampled P1 process peak MiB:", peak+0}' \
    "$out.gpu.csv"
printf 'probe exit %s\n' "$probe_exit"
```

每个新目录使用独立的 Warp、Inductor 和 Triton 缓存。首次耗时包含对应路径的编译和初始化，稳态取同一进程中已经完成图录制后的重放。GPU 进程显存为 200 ms 采样的进程峰值。PyTorch 分配器的峰值则单独统计，不包含 Warp 和驱动的分配。

## 日志、checkpoint 和 W&B

- 验收脚本在指定输出目录启动上游 Runner。控制台输出重定向至 `<run-dir>.console.log`，上游日志目录为 `<run-dir>/logs/SuperMimic-GenCoord-G1/<timestamp>/`，在保存点写入 `world_model.pt`、`actor.pt`、`critic.pt`。这些是模型权重，精确断点续训还需要优化器、迭代步与完整恢复入口。
- P1 使用 `WANDB_MODE=offline`，指标落盘到 `<run-dir>/wandb/offline-run-*/run-*.wandb`。验收脚本令 `registry_name=None`，且在进程内跳过上游 checkpoint artifact 上传及远程清理回调。上游源码不改动。
- 后续采用真实本地片段时，上游 CLI 的 `--motion-file` 会清空 registry 参数。默认 CLI 会尝试下载 LAFAN registry artifact，`wandb_run_path` 会访问远端 checkpoint，默认播放和 benchmark 入口也调用 W&B API。离线训练应继续使用本地 motion 文件及经过验证的本地保存入口。需要离线上游完整训练或从本地 checkpoint 播放时，单独验证对应入口和 artifact 策略。

## 实测结果

**P1 已通过。** 通过运行目录为 `G1_work/runs/p1-cold-02-20261124`。脚本 SHA256 为 `0ff36c6d75fd6c4aba778d4c36f371d06c3e074395008e9a2043fae535903a97`，退出 0。Mac 完成 Python 语法检查，5090 完成 Ruff 检查及 GPU 验收。

| 检查 | 结果 |
| --- | --- |
| CUDA 张量 | GPU 的 16 × 16 矩阵乘法与 CPU 逐元素完全一致，校验和 67721216 |
| CUDA 物理与复位 | 两个 Warp 世界均从 0.2 m 落地，500 步后球心 0.0496328 m，复位后回到初态，验证了 mjlab 的 CUDA Graph |
| 实际训练编译 | 原版 G1 的 mjlab 环境与上游 Runner 无窗口启动。36 次环境转换，世界模型和策略各更新 7 次。实际运行 `torch.compile` → Inductor/Triton、BF16 前向、AOTAutograd 反向、优化器更新，以及世界模型和策略的 CUDA Graph 录制与重放。Triton 缓存生成 586 个 cubin 文件 |
| 自动微分 | 三组模型参数均有更新且保持有限值，策略每次梯度范数均有限且非零，末次为 1.7331。末次世界模型状态损失 0.29427，Critic 损失 0.00060 |
| 本地 checkpoint | Runner 在第 0、8 次迭代保存。最终三份权重用 `torch.load(map_location="cpu", weights_only=True)` 重读并与运行结束时的参数逐项比较 |
| W&B | 本地 offline run 文件 58910 字节，结束时报告训练指标和吞吐。未同步到云端 |
| 显存 | 本进程采样峰值 1102 MiB。PyTorch 训练段峰值 allocated 97.7 MiB、reserved 234.0 MiB |

| 测量段 | 首次或初始化（秒） | CUDA Graph 录制对应更新（秒） | 稳态 |
| --- | ---: | ---: | ---: |
| 两世界球体 Warp | 初始化、编译和录图 16.592986，随后第一步 0.000976 | 初始化内 | 499 步均值 0.131 ms/步 |
| 原版 G1 环境 + Runner | 52.333825 | — | — |
| 世界模型更新 | 9.266825 | 0.006108 | 三次重放中位数 0.736 ms/更新 |
| 策略和 Critic 更新 | 102.518906 | 0.034503 | 三次重放中位数 4.217 ms/更新 |
| Runner 循环、日志和导出 | 118.460025 | — | — |

策略和世界模型的首次更新包含编译及第一次执行，第四次更新包含录图与第一次重放。显存和耗时对应上述小批量夹具，该 GPU 当时另有约 1386 MiB 的独立进程分配。正式批量与长时稳定性需用后续工作负载测量。

原始证据均位于 5090：

- `G1_work/runs/p1-cold-02-20261124.console.log` 为命令输出，`G1_work/runs/p1-cold-02-20261124.gpu.csv` 为采样记录，验收进程 PID 2030967。
- `G1_work/runs/p1-cold-02-20261124/logs/SuperMimic-GenCoord-G1/2026-11-24_20-09-20/` 包含 `world_model.pt`（35281 字节）、`actor.pt`（244101 字节）、`critic.pt`（107253 字节），另有自动触发的 ONNX 文件。部署精度未验收。
- `G1_work/runs/p1-cold-02-20261124/wandb/offline-run-20261124_200920-8r19j1rk/run-8r19j1rk.wandb` 为离线指标记录。
- 首次尝试 `p1-cold-20261124` 退出 1，球体落地后，复位断言将 mjlab 的 `TorchArray` 与 PyTorch 张量直接比较。修正脚本以同步后克隆张量，再以全新缓存完成通过运行。两个官方仓库和依赖版本全程保持一致。

## 交接与范围

P1 快照 `p1-20261124-v1` 记录验收脚本、环境清单、路径模板和说明文档。同步前核对服务器目标文件，使用 SHA256 清单对两端交接文件做逐项验证。完整日志、缓存、虚拟环境和临时模型留在服务器本地。

P1 验收范围是 5090 环境和原版 G1 的最小训练前置检查。正式数据目录仍为空，背包任务、BONES 和正式训练尚未开始。下一阶段在 Mac 开发 P2 背包任务组装，在 5090 的 `Supermimic` 环境验证其执行器映射和物理行为。
