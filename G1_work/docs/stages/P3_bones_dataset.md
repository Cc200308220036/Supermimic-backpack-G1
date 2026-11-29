# P3 BONES-SEED G1 基础运动子集

执行日期为 2026 年 11 月 24 日（UTC+8）。Mac 开发和验证转换逻辑并检查预览，5090 使用 P1 的 `Supermimic` 环境处理正式数据和核对 P2 背包场景。

## 数据来源与格式

5090 使用已有 Hugging Face 授权，访问 `bones-studio/seed` 并固定 revision `2f59b2077b9da34dd4e43618e705c7cb962c9a66`。只获取 G1 与 v004 CSV 元数据。当前项目的读取路径为 `data/raw/bones_seed/<revision>/`。 [数据集](https://huggingface.co/datasets/bones-studio/seed) · [固定版本的文件列表](https://huggingface.co/datasets/bones-studio/seed/tree/2f59b2077b9da34dd4e43618e705c7cb962c9a66)

| 文件 | 字节 | 固定 SHA256 |
| --- | ---: | --- |
| `g1.tar.gz` | 23499973647 | `52580ea8bced72ea9e2ff1e7b68f01c51c7f1099581e9a46b7c87e1dec106d8a` |
| `metadata/seed_metadata_v004.csv` | 146411608 | `71d09422034946d17dbb0db027d569408c486545bdb12f7979d55e6ffd9bbc39` |

实际下载退出 0，耗时 41 分 7.591 秒，两个文件于 21:13 落盘。5090 按文件重算 SHA256，耗时 14.198 秒。日志位于 `runs/p3-bones-download-20261124.log` 和 `runs/p3-official-20261124/source-sha256.log`。

正式样本表头为帧序号、3 个根部平移、3 个根部欧拉角和 29 个命名关节列，共 36 列。发布方卡片概述了 G1 CSV，NVIDIA 转换说明给出 120 Hz、cm、度和外禀 xyz 欧拉角。首个样本的 939 帧与 v004 的 120 Hz 帧数一致，根部高度和足底几何在 P2 场景得到交叉核对。v004 实际字段名为 `move_g1_path`。 [数据卡](https://huggingface.co/datasets/bones-studio/seed) · [NVIDIA G1 CSV 转换说明](https://github.com/NVlabs/ProtoMotions/blob/main/docs/source/getting_started/seed_g1_csv_preparation.rst)

转换器按表头名称映射至 P2 实测的 29 关节顺序，拒绝缺列、重复列、跳帧、非有限值和明显帧数不符。内部计算使用 m、rad 和连续单位四元数 wxyz。根部平移和关节角线性重采样，姿态用最短弧 SLERP。输出时间取从第 0 帧起不越过源片段末尾的 50 Hz 网格。速度按 clip 独立计算，角速度用相邻姿态的世界系相对旋转，端点单侧差分。使用独立 clip 目录发布 NPZ 和来源清单，重跑核对输入、工具、映射及输出哈希。 [转换配置](../../configs/data/bones_seed_g1.json) · [P2 控制清单](../../configs/robot/g1_backpack_control_contract.json)

## 复现入口

从 5090 的 `G1_work` 运行以下命令。实际下载调用现有 uv 的独立工具环境，训练解释器保持 P1 固定版本。

```bash
cd /home/jeir/cyw/SuperMimic_ws/G1_work
P=.venv/Supermimic/bin/python
revision=2f59b2077b9da34dd4e43618e705c7cb962c9a66
raw="$PWD/data/raw/bones_seed/$revision"
npz="$PWD/data/processed/bones_seed/$revision/50hz-v1"
run="$PWD/runs/p3-official-20261124"
mkdir -p "$raw" "$run"
"$HOME/.local/bin/uv" tool run --from huggingface_hub hf download bones-studio/seed \
    --repo-type dataset --revision "$revision" --local-dir "$raw" \
    metadata/seed_metadata_v004.csv g1.tar.gz
sha256sum "$raw/g1.tar.gz" "$raw/metadata/seed_metadata_v004.csv"
"$P" -B -m unittest discover -s tests -p test_bones_seed.py -v
"$P" -B -m data_tools.bones_seed select "$raw/metadata/seed_metadata_v004.csv" \
    "$run/candidates-regenerated.json" --per-category 24
```

复现本轮的精确候选顺序时，使用已归档清单。该清单把先验收的行走样本放在首位，其余候选按元数据筛选。合成夹具用于恒定线速度、关节速度及已知世界轴旋转测试。 [正式候选清单](../../configs/data/bones_seed_candidates.json)

```bash
"$P" -B -m data_tools.bones_seed extract "$raw/g1.tar.gz" configs/data/bones_seed_candidates.json "$raw"
"$P" -B -m data_tools.bones_seed convert configs/data/bones_seed_candidates.json "$raw" "$npz" \
    "$run/conversion.json" --input-fps 120
env -u DISPLAY -u WAYLAND_DISPLAY MUJOCO_GL=egl "$P" -B -m data_tools.review_bones \
    "$run/conversion.json" "$npz" "$run/review.json" \
    --robot-xml ../g1_backpack_mjlab/xmls/g1.xml --write-splits
```

批量转换逐片段报告失败。筛选复用 P2 训练场景并通过真正的 mjlab MotionLoader 加载参考，在 GPU 计算 FK，在 MuJoCo 检查足底高度、非足底地面穿插、包体穿插及关节限位。候选类别同时核对根部位移、航向或停步速度。初始阈值固定在配置中，拒绝项保留对应原因。筛查结果为运动学参考检查，后续闭环评测验证动态支撑。 [筛查工具](../../data_tools/review_bones.py)

## 单片段实测

`walk_180_R_001__A084` 从 939 帧（0–938）转换为 391 帧，输入和输出的采样跨度分别为 7.8167 秒和 7.8 秒。向前平均速度约 0.585 m/s，平均横向速度绝对值约 0.081 m/s。单位四元数的最大误差为 5.96 × 10⁻⁸。GPU FK 与 MuJoCo 对照的最大位置误差约 2.43 × 10⁻⁷ m。脚底最低点约为 −22.0 mm，悬空帧比例为 0，未检出背包穿插。

5090 另用 SciPy 的旋转与 SLERP 实现独立核对全部姿态，最大旋转差约 7.84 × 10⁻⁸ rad，世界系角速度最大分量差约 5.56 × 10⁻⁸ rad/s。Mac 原生 MuJoCo 载入同一 NPZ，复核了全部 391 帧、29 个具名关节和相同的最低足底高度。

运动学预览取该片段前 6 秒，在 5090 用 EGL 渲染。Mac 核查了六帧接触表，画面显示背包随躯干运动及交替步态。预览通过直接写入参考位姿生成。视频同时保存在 Mac 的 `artifacts/p3/p3-bones-preview.mp4` 和 5090 的 `runs/p3-bones-preview.mp4`。

## 正式子集与验收

**P3 已通过。** 完整归档校验后，正式处理 97 个候选。定向提取耗时 140.784 秒，其中 33 个已经在试筛中完整提取。97 个片段均通过格式与帧数校验，转换耗时 0.599 秒。运动学筛查耗时 14.333 秒，77 个片段通过、20 个拒绝。每类选用至多 12 段，29 个通过筛查的片段留作备选。

| 类别 | 训练 | 验证 | 备选 | 拒绝 |
| --- | ---: | ---: | ---: | ---: |
| 前行 | 9 | 3 | 2 | 11 |
| 站立 | 9 | 3 | 8 | 4 |
| 停步 | 10 | 2 | 8 | 4 |
| 转向 | 9 | 3 | 11 | 1 |
| 合计 | 37 | 11 | 29 | 20 |

运动学拒绝涉及前行方向不符 10 段、站立位移过大 1 段、足底穿地过深 3 段和背包穿插过深 6 段。阈值为工程筛选设置，来源与逐段结果均可复查。背包 G1 的闭环控制效果属于 P4 和后续评测。

按 v004 采集者分组，训练 31 组、验证 7 组，组间无重叠，并去除了镜像片段。实际用 mjlab MotionLoader 在 5090 分别载入训练 9388 帧和验证 2747 帧，逐段核对六个张量的首尾和 `motion_ends`。每个片段的速度在独立时间轴计算。首个行走片段进入训练组，重跑验证了可复用既有输出。 [数据清单与拒绝理由](../../configs/data/bones_seed_subset_manifest.json) · [训练列表](../../configs/data/bones_seed_train.txt) · [验证列表](../../configs/data/bones_seed_validation.txt)

两份列表的每一行都相对于 5090 的 `G1_work/`。官方处理日志与完整逐片段表头报告位于 `runs/p3-official-20261124/`。原包、原始 CSV、正式 NPZ 和日志保留在 5090。Mac 保留同哈希的首个 `artifacts/p3/pilot_motion.npz` 及预览。脚本、配置、清单和交接文档以 `p3-20261124-v1` 在两端按 SHA256 核对。

下一阶段为 P4 背包任务的小规模训练检查，首轮可以从训练列表中的已验收行走片段起步。本轮截止至数据验收。
