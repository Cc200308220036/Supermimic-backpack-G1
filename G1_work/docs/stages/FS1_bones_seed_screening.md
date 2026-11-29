# FS1 BONES-SEED G1 全库转换、筛选与划分

2026 年 11 月 25 日，RTX 5090 Linux 主机。**FS1 通过，可交接 FS2。** 36 块全量处理、142,220 段对账、发布文件重载、整组隔离和两套自然长走覆盖均已复核。FS2 尚未启动。 [完成记录](../../data/processed/bones_seed/2f59b2077b9da34dd4e43618e705c7cb962c9a66/50hz-full-v1/READY.json)

## 全库结果

| 项目 | 段数 | 帧数 |
| --- | ---: | ---: |
| 归档匹配 | 142,220 | 120 Hz 共 124,554,605 帧，50 Hz 共 51,915,358 帧 |
| 合格 | 62,227 | 50 Hz 共 25,162,878 帧 |
| 拒绝 | 16,568 | |
| 隔离 | 63,425 | |

归档共 142,346 个成员，包括 126 个目录。读至压缩流结束，核对归档结尾、文件大小和源身份。原始普通成员共 51,527,587,825 字节。两种采样率合计检查 176,469,963 个几何帧。所有源片均满足 v004 帧数和参考形状检查。合格参考首末帧跨度合计 139.448 小时，按控制步累计 139.794 小时。 [归档复核](../../runs/bones-full-20261125-fs1-v1/archive.json) · [类别及划分统计](../../data/processed/bones_seed/2f59b2077b9da34dd4e43618e705c7cb962c9a66/50hz-full-v1/release/counts.csv) · [逐段账本](../../data/processed/bones_seed/2f59b2077b9da34dd4e43618e705c7cb962c9a66/50hz-full-v1/release/segments.jsonl)

| 划分 | 段数 | 采集者及联合组数 | 50 Hz 帧数 | 控制小时 |
| --- | ---: | ---: | ---: | ---: |
| 训练 | 53,545 | 378 | 20,835,401 | 115.752 |
| 调参验证 | 3,050 | 47 | 1,430,856 | 7.949 |
| 独立测试 | 2,818 | 47 | 1,831,602 | 10.176 |
| 历史专用验证 | 2,814 | 12 | 1,065,019 | 5.917 |

全库形成 522 个联合组，其中 78 组有历史曝光。确认镜像 71,088 对，跨来源字节完全重复与已确认近重复均为 0。近重复结论限于现有来源与人工资料。由独立测试、调参验证到训练依次按 v2 分配。逆序重算组别、清单和覆盖结果一致，各集合在稳定标识、采集者、原始 take、确认派生和字节相同记录上的交集为空。A022 的自然长走归历史专用验证，旧 48/81 段协议继续用于历史回归。 [分组与发布报告](../../data/processed/bones_seed/2f59b2077b9da34dd4e43618e705c7cb962c9a66/50hz-full-v1/release/report.json) · [整组划分清单](../../data/processed/bones_seed/2f59b2077b9da34dd4e43618e705c7cb962c9a66/50hz-full-v1/release)

## 自然长走

未曝光原片的 275 段 ≥20 秒候选和 148 段 ≥30 秒候选中，几何检查合格的分别为 214 和 116 段。对 76 段登记了连续原始帧、实测步行区间及过渡证据，使用这些证据计算步速。两份评测记录逐段引用原片参考、原始跨度、实测速带与过渡区间，普通时限为 50 Hz 参考帧数加 50 个控制步。

| 套件 | 原片 | 采集者 / 组 | ≥30 秒片段 / 来源 | 实测速带 | 起步 / 停步 / 转向 |
| --- | ---: | ---: | ---: | --- | ---: |
| 独立测试 | 27 | 8 / 8 | 23 / 23 | 0–0.5、0.5–1.0 米/秒 | 26 / 26 / 24 |
| 调参验证 | 20 | 8 / 8 | 7 / 7 | 0–0.5、0.5–1.0 米/秒 | 16 / 17 / 4 |

独立测试源跨度为 20.483–179.567 秒，调参验证为 20.517–111.658 秒。两套均通过覆盖检查。 [独立测试长走清单](../../data/processed/bones_seed/2f59b2077b9da34dd4e43618e705c7cb962c9a66/50hz-full-v1/release/independent_test_natural_long_walk.json) · [调参验证长走清单](../../data/processed/bones_seed/2f59b2077b9da34dd4e43618e705c7cb962c9a66/50hz-full-v1/release/tuning_validation_natural_long_walk.json) · [原始帧复核登记](../../runs/bones-full-20261125-fs1-v1/walking_reviews.jsonl)

## 耗时与验收

首条全库运行记录到归档复核结束为 31 分 24 秒，含两次暂停和续跑。36 块累计耗时 1,711.77 秒，约 10.31 万几何帧/秒。发布报告用时 62.65 秒，完整复验用时 73.53 秒。转换进程常驻内存合计峰值 5.04 GiB，发布复验进程峰值 5.25 GiB。转换临时写入峰值约 301 MiB，发布临时目录提交时约 1.14 GiB，全程记录的最低可用磁盘约 233.2 GiB，转换期间最低主机可用内存约 42.34 GiB。 [发布资源采样](../../runs/bones-full-20261125-fs1-v1/publication-resources.jsonl)

复验重读了 36 块的全部参考、逐段记录及发布文件，核对尺寸、完整性、六类数组、帧数、原始与输出索引。八段历史小样与全库所得逐项一致。用原加载器在中央处理器上按三份清单各取两段，复核 26,842 帧，累计独占末帧位置为 787、1,574、5,401、9,228、18,035、26,842，六类数组在各段边界均与独立文件一致。工程单元测试 20 项、定向复跑 8 项均通过。 [发布复验](../../runs/bones-full-20261125-fs1-v1/publication_verification.json) · [定向测试](../../runs/bones-full-20261125-fs1-v1/directed-tests.log)

## 接手与小批次

工程根目录为 `/home/jeir/cyw/SuperMimic_ws/G1_work`。接手时按原命令核验 FS0 的 39 个登记文件，`release_fs1` 为真。两份 v2 协议与交接记录一致。源版本、归档大小和 v004 元数据由源配置、P3 固定记录和 FS0 相互核对。匹配普通成员有 142,220 段，采集者 522 位。元数据合计 124,554,605 个 120 Hz 帧，估算 51,915,358 个 50 Hz 帧。

八段小样覆盖正常走、快走、急停、转向、站立、自然长走和两条历史拒绝。四元数范数及关节顺序通过检查，六段合格输出共 3,101 帧。原有加载器在中央处理器上逐段复核六类数组，累计独占末帧位置为 391、642、926、1,177、2,209、3,101。

A417 快走右足参考触地候选在 120 Hz 为 17 次，在 50 Hz 为 15 次。A021 的足底穿地和 A062 的背包穿插在两套位姿采样中均重现。八段合计 15,120 个几何采样帧。小样总耗时 12.72 秒，双进程处理含初始化为 5.85 秒，约 1.37 段/秒、2,585 几何帧/秒，进程常驻内存合计峰值 3.32 GiB，采样临时写入峰值 1.10 MiB。按小样处理速度直接估算约 19 小时，受一次性初始化影响。首个满块实测约 95,421 几何帧/秒，据此估算转换约 31 分钟，另计重读和最终验收。 [小批次实测](../../runs/bones-full-20261125-fs1-v1/sample/report.json)

| 样本 | 120 / 50 Hz 实测 | 处置 |
| --- | --- | --- |
| A021 自然长走 | 足底最低 −40.85 / −40.51 毫米 | 拒绝 |
| A062 双手置背 | 背包穿插最深 74.04 / 74.04 毫米 | 拒绝 |
| A022 历史自然长走 | 原始跨度 20.625 秒，输出跨度 20.62 秒，控制时长 20.64 秒 | 几何合格，归历史验证 |

全库转换后补充复核 A361 原地跳高。120 Hz 第 118–169 帧及 50 Hz 第 50–70 帧记录双足离地、骨盆上升到顶点后下降。两种采样率均在这段腾空之前测得独立的背包穿插，最深为 26.54 / 26.31 毫米，保留拒绝结论。 [原始及输出位姿测量](../../runs/bones-full-20261125-fs1-v1/flight_sample/measurements.json) · [复核记录](../../runs/bones-full-20261125-fs1-v1/flight_sample/review.json)

## 数据处理

根平移和 29 关节角在片内线性插值，根姿态按连续单位四元数做最短弧球面线性插值，速度逐段计算。逐行核对 36 个具名列、有限值、连续整数帧号，以及与 v004 完全一致的源帧数。账本分别登记源首末帧跨度、输出首末帧跨度与控制时长。

两种采样率使用同一个 4.1 kg 背包平地场景。几何程序沿用 FS0 的模型编译、MuJoCo 前向位置及碰撞查询，记录足底极值、背包和非足底接触、关节超限及相应帧。任一采样率下足底低于平面 35 毫米、背包穿插深于 20 毫米或关节超限大于 0.05 弧度时拒绝。外部支撑、腾空和非足底支撑疑例留作复核。筛选记录描述参考位姿及碰撞几何。本阶段未进行物理闭环。

运行包含一个归档读取器、两个中央处理器转换进程、一个在写块。块大小先触及 2 GiB 原件、400 万估算参考帧或 4,096 段时切换。预留 40 GiB 磁盘和 12 GiB 主机可用内存。运行先后两次因连续换出暂停，保持已提交块。续跑时重验块、账本和有序回读的原件，仅继续其后转换。第二次暂停后向 Linux 提示回收本次读取已消费的归档文件缓存，并沿用原有资源检查。 [进度与暂停记录](../../runs/bones-full-20261125-fs1-v1/progress.jsonl) · [缓存回收记录](../../runs/bones-full-20261125-fs1-v1/cache-advice.jsonl)

## 复现

从工程根运行以下命令。

```bash
FS1_RUN=runs/bones-full-20261125-fs1-v1
FS1_VERSION=2f59b2077b9da34dd4e43618e705c7cb962c9a66
FS1_OUT=data/processed/bones_seed/$FS1_VERSION/50hz-full-v1
FS1_ARCHIVE=data/raw/bones_seed/$FS1_VERSION/g1.tar.gz
mkdir -p "$FS1_RUN/tmp"
export TMPDIR="$PWD/$FS1_RUN/tmp"

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/Supermimic/bin/python -B -m data_tools.fs1 sample --run "$FS1_RUN" --output "$FS1_OUT"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/Supermimic/bin/python -B "$FS1_RUN/resume_with_cache_advice.py" --run "$FS1_RUN" --output "$FS1_OUT" --archive "$FS1_ARCHIVE"
.venv/Supermimic/bin/python -B -m data_tools.fs1_walk_review --output "$FS1_OUT" --register "$FS1_RUN/walking_review_intervals.json" --records "$FS1_RUN/walking_reviews.jsonl"
if test ! -d "$FS1_RUN/flight_sample"; then
  .venv/Supermimic/bin/python -B -m data_tools.fs1_flight_review --archive "$FS1_ARCHIVE" --block "$FS1_OUT/block-00001" --ordinal 571 --output "$FS1_RUN/flight_sample"
fi
.venv/Supermimic/bin/python -B -m unittest discover -s tests -p 'test_fs*.py' -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/Supermimic/bin/python -B -m data_tools.fs1 publish --run "$FS1_RUN" --output "$FS1_OUT"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/Supermimic/bin/python -B -m data_tools.fs1 verify --run "$FS1_RUN" --output "$FS1_OUT"
```

FS0 复核文件登记了当时的 `docs/STATUS.md`。更新当前状态后，FS1 复跑核验接手时保留的原始状态副本。 [接手状态副本](../../runs/bones-full-20261125-fs1-v1/fs0_status_at_handoff.md)

在新目录复跑划分时使用同一份步行区间复核记录和腾空复核结论。复验已有数据只需执行最后一条命令。


