# P4 背包 G1 小规模训练链路验收开发计划

本文件供下一窗口在 5090 实施。P1 环境、P2 背包任务和 P3 数据均已通过。P4 尚未开始，本文所列新入口和配置以实际实现为准。P4 验收 collect → fit → imagine → update → save → reload → physical rollout。动作质量和模型选择在 P5 验收。 [P5 开发计划](P5_motion_training_plan.md)

## 1. 接手基线

| 项目 | 固定值 |
| --- | --- |
| Linux 工作目录 | /home/jeir/cyw/SuperMimic_ws/G1_work |
| Python | .venv/Supermimic/bin/python，CPython 3.13.18 |
| SuperMimic / mjlab | 5fb92297ab4fe3d86629d9f0c635334791bb0d5f / 379c55e88b1dec73f93943e524a879b2ebbf45c5 |
| 任务 | training/backpack_task.py 的 register_backpack_task，ID SuperMimic-GenCoord-G1-Backpack |
| 模型 | ../g1_backpack_mjlab/xmls/g1.xml，4.1 kg 固定背包，整机 37.441142 kg |
| 时序 | 5 ms 物理步、4 次 decimation、20 ms 策略步、50 Hz 参考 |
| BONES-SEED | revision 2f59b2077b9da34dd4e43618e705c7cb962c9a66，37 段训练、11 段验证 |
| 单片段 | 训练列表首行 walk_180_R_001__A084，391 帧，采样跨度 7.8 s |
| 单片段 NPZ SHA256 | 6bb0c5d6971ee0cfb6ab8810425cc1cbffbbd58bdf522c31aae25a0c20906a1c |

P1 用原版 G1 和合成夹具验证了 CUDA Graph、编译及反向传播。P2 实测了有效载荷、接触和 29 通道映射。P3 的行走预览逐帧写入普通 G1 重定向的骨盆位姿和关节角。P4 允许重置时初始化参考状态，重置之后由 Actor 通过关节目标驱动，浮动基座由物理仿真积分。 [P1 环境](P1_environment.md) · [P2 背包](P2_backpack_task.md) · [P3 数据](P3_bones_dataset.md)

以下只读命令可直接运行。开始时检查 GPU 占用和两个固定工作树。启动入口还须逐一校验所选 NPZ 的 SHA256，清单中的路径均相对于 G1_work。

    cd /home/jeir/cyw/SuperMimic_ws/G1_work
    P="$PWD/.venv/Supermimic/bin/python"
    "$P" --version
    nvidia-smi
    for repo in ../supermimic-main ../mjlab_research; do
        git -C "$repo" rev-parse HEAD
        git -C "$repo" status --short
    done
    pilot="$(head -n 1 configs/data/bones_seed_train.txt)"
    sha256sum "$pilot" configs/data/bones_seed_subset_manifest.json \
        configs/data/bones_seed_train.txt configs/data/bones_seed_validation.txt \
        configs/robot/g1_backpack_control_contract.json ../g1_backpack_mjlab/xmls/g1.xml

## 2. 入口及产物

| 建议路径 | 实现与检查 |
| --- | --- |
| training/train_backpack.py | 注册任务，解析本地片段或有序列表，查验数据，构造显式 Runner 和环境配置，调用上游运行逻辑 |
| configs/train/p4_smoke.* | 保存单片段和小集合的初始配置、预算与 seed，启动时另存解析后的实际配置 |
| training/check_checkpoint.py | 从本地快照在新进程重建模型，严格加载三份权重并校验固定输入输出 |
| evaluation/ | 可复用的本地 checkpoint 单片段物理回放，提供逐步记录、结束原因和可选录像 |
| runs/<run-id>/ | 保存实际配置、console、W&B 离线记录、分段性能、版本化 checkpoint 和物理回放 |
| docs/stages/P4_training_smoke.md | 记录实测命令、哈希、性能、检查结果和交给 P5 的路径 |

先调用 register_backpack_task，再用 load_env_cfg 获取训练配置。在 create_env 前设置 cfg.commands["motion"].motion_file 和 sampling_mode。单片段传绝对路径字符串，多片段传按训练列表顺序排列的绝对路径列表。使用 P3 manifest 校验这些文件，持久化有序列表和累积 motion_ends。复用 setup_device、create_env 和 SuperMimicRunner，把本地保存的扩展留在 G1_work。确需改动上游时，把最小补丁和回归结果保存到 G1_work/patches，并记录适用 commit。

## 3. 训练与控制契约

- 显式指定 representation=gencoord、actor_obs=proprio、history_length=10，motion slot 为 1.0，velocity slot 为 0.0。策略使用 ActorCriticPolicyLearnerCfg，沿用 14 个追踪体与 pelvis 锚点。
- 本体观测单帧 93 维，依次为投影重力 3、机体角速度 3、相对默认姿态的关节角 29、关节速度 29、上一动作 29。历史按旧到新排列，重置时首帧填满。环境全状态 71 维，Actor motion goal 640 维，环境 goal 670 维。目标窗口为 10 帧、stride 5，在本片段末端钳位。目标窗口与传感器历史分别核对。
- Actor 产生 29 个原始动作，关节目标沿用 P2 的 nominal_offset + raw_action × scale − encoder_bias。入口无额外 clip，原版执行器力矩限制生效。小样本同时记录原始动作、实际目标和实际力矩，定位通道映射与饱和。
- P4 起步采用 start，Runner 和 motion command 均在构造前设为 start。多片段会随机选片段的起点。单片段诊断建议把根位姿扰动、根速度扰动和关节初始扰动均设为零，记录实际值，并区分启动时随机化。
- 保留原版 foot_friction、base_com、encoder_bias 并记录实际生效值和 context 列顺序。名义回放可将其固定为常数，但要保持训练期 context 维度与模型归一化一致。当前 SimContext 至少需要一个配置的随机化事件。上游也会在本体观测及历史环中加入噪声，名义回放需明确控制这一路径，mjlab 的 observation corruption 只覆盖其自身入口。

## 4. 运行顺序和起始值

下表为建议值。按实测显存、合法监督窗口和更新次数调整，保存实际参数。先用 P1 同级的小网络，例如三组隐藏宽度各为 (32,32)、latent 8、seed 42。

| 步骤 | 输入 | 建议起始配置 | 证据 |
| --- | --- | --- | --- |
| A 单片段 | 训练首段 | env 8，buffer 128，WM batch 32 / horizon 8，策略 batch 32 / horizon 4，WM 与策略各 1 batch/update，replay_ratio 32，max_iterations 33，save_interval 16 | WM、Actor、Critic 有真实更新，本地 post-update 快照可加载 |
| B 小集合 | 有序加载全部 37 段训练参考 | env 64，buffer 256，WM batch 128 / horizon 8，策略 batch 128 / horizon 8，各 1 batch/update，replay_ratio 16，max_iterations 65，save_interval 32 | 实际采样多个 clip，验证历史/片段边界并重做保存、加载和回放 |
| C 规模探测 | 同 B | 单独提高至 128 env，再视显存测试 256；重算更新比，保留 B 复现点 | 得到 P5 的硬件预算参考。若需更大网络，以独立 run 测量 |

固定版本调度公式为 num_envs / (wm.num_batches × wm.batch_size × wm.horizon) × replay_ratio。A、B 名义值均约一轮更新/次 collect，实际次数扣除暖身及无合法监督窗口的情况。迭代从 0 开始保存。用 step 32/64 或显式末次保存证明更新后快照，step 0 留作未更新基线。换 batch、horizon 或 shape 时记录是否触发编译。

## 5. 必查的回放、梯度和性能证据

| 检查 | 最小证据 |
| --- | --- |
| 时间配对 | 小样本记录 env、clip、动作前 motion_time、前后状态、action、prev_action、context 和终止。原始动作和执行器目标分开记录。证明采样窗口中的下一状态是上一动作的真实后继 |
| 重置与边界 | 分别覆盖 terminated、时限、motion_end、跨 clip、环形 buffer 和 10 帧历史 padding。用近末帧诊断或长回放主动触发边界，短 smoke 通常跑不到 391 帧的末端 |
| WM | horizon=8 对应 8 条记录、7 个监督转移。记录根部/关节分项、损失、有限梯度及一次前后权重变化。缓冲已填 8 步仍可能没有合法窗口，先检查 reset 和连续存活长度 |
| 策略 BPTT | 想象时冻结 dynamics 参数，保留动作到想象回报的梯度路径。检查 Actor 有有限非零梯度且参数更新，同时该策略更新期间 dynamics 参数固定。物理采样和评测推理可用无梯度路径 |
| Critic | 核查 bootstrap、GAE 与 done/survival，记录目标、损失和权重变化。想象奖励与真实物理评分分别保存 |
| 性能 | 分段记录初始化、首次编译及图录制、稳态 collect/fit/policy update 和保存耗时。GPU 同步计时与吞吐计时分别配置，报告 env steps/s、updates/s、Torch allocated/reserved 和 GPU 进程峰值 |

排查入口位于 SuperMimicRunner.step、_step_and_store 与 _advance_sim_history，ReplayBuffer.sample 与 sample_causal，WorldModelLearner._rollout、WorldModelEnv.reset/step 和 ActorCriticPolicyLearner。终止记录用 manager 的独立布尔项保留同时发生的 anchor failure、motion_end 和 time_out。聚合 done 用于控制流程，评测判定使用逐项证据。追踪实际 reset 后第一帧和目标推进次序。

## 6. 本地 checkpoint 和物理回放

初轮用 WANDB_MODE=offline，显式 registry_name=None、wandb_run_path=None。上游默认 CLI 可走示例 registry。上游 log_model_artifact 内含远端 API 查询与清理，P1 只在验收脚本内跳过该回调。P4 开发显式本地保存适配，保留离线指标与 console，检查本地模式不调用远端 artifact 路径。P3 训练集有 9388 帧，使用 proprio 时会命中上游不超过 15000 帧的自动 ONNX 导出分支；要把导出、训练、保存分别定位。P4 最低交付为原生 PyTorch 权重。

版本目录示例为 iter-000032/。保存 world_model.pt、actor.pt、critic.pt、实际配置、数据/关节/代码版本、实际步数和逐文件 SHA256。先写临时目录再发布完成快照。Actor state dict 含其归一化，WM bundle 含 dynamics 与 sim context。需要宣称精确续训时另验优化器、回放、采样/调度、归一化更新进度和 RNG。

新进程按快照重建网络和任务，严格加载三份权重，对固定输入核对 Actor、WM、Critic 的输出与容差。然后用加载后的 Actor 在正常重力和接触下驱动首段行走参考。保留参考索引、骨盆位置与俯仰、关节状态、足底和背包接触、结束原因及可选短录像。P4 的物理回放可记录自然早停，前提是能够定位真实终止，并有独立的末帧边界检查。

## 7. 排障与通过条件

| 现象 | 首查 |
| --- | --- |
| 初次更新很慢、显存跳升 | 区分编译和稳态。分别看 env/buffer 常驻量、BPTT batch × horizon 峰值及其他 GPU 进程，再一次改一个参数 |
| 全部环境很快早停 | 初始扰动、历史填充、动作映射和接触，之后再检查控制能力 |
| 没有合法窗口或损失空白 | replay 暖身、频繁 reset、clip 标签和实际更新计数 |
| WM 更新但 Actor 无梯度 | 想象 rollout 是否有误加 no_grad 或 detach，及 Actor/critic 优化器 |
| 权重尺寸不符或保存失败 | 实际网络、context 和历史长度，权重版本，artifact 与 ONNX 的独立路径 |

只有单片段及小集合均完成实际采样和更新，WM、Actor、Critic 均有数值与权重证据，并在新进程重载和完成可解释的物理回放，才将 P4 标为通过。把配置、日志、快照、回放和性能记录交给 P5。 [P5 开发计划](P5_motion_training_plan.md)
