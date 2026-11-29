# FS3 按键与拨杆扩充训练手册

本轮先开发采样与同步录像，再运行 B 组短程检查和 8192 轮专项训练。工程根目录为 `/home/jeir/cyw/SuperMimic_ws/G1_work`，解释器使用 `.venv/Supermimic/bin/python`。用上一轮全覆盖的第 43455 轮作为初始权重，`motion / velocity = 1.0 / 0.0`。交付训练快照、调参和独立测试结果，以及随物理仿真执行同步录下的录像。部署继续使用现有 P5 动作模仿包。 [上一轮实测](FS3_bones_seed_full_frames.md) · [起始权重](../../runs/bones-full-20261126-fs3-frame-v1/formal/checkpoints/iter-043455)

## 1. 训练问题与数据

本轮要验证增加各高度的按钮和拨杆参考，是否能让机器人下蹲更贴近参考、伸收手更准确、停得更稳。现有第 43455 轮已在两个种子下自然完成 172/172 段独立按键与拨杆参考，手腕相对骨盆平均误差为 4.9 厘米。展示过的低位片段在参考伸手最远时，实测骨盆比参考高 18.4 厘米。 [上一轮按键结果](../../runs/bones-full-20261126-fs3-frame-v1/button-results.json)

- B 组以已核验的 `50hz-full-v3` 训练包的 53,553 段、20,840,345 帧为基础，从原调参组转入 A480 的 22 段和 A486 的 42 段。新增是 32 条原始录制及各自镜像，共 24 段按钮、40 段拨杆、12,594 帧。新训练包合计 **53,617 段、20,852,939 帧**，专项池有 72 段。
- 以采集者、关联组标识和原始录制标识核对交集。同组另外 13 段非按键动作暂存。新按键调参集为 28 段，和 B 组训练在上述三个字段上分开。移入后，正中位和低位的表现通过最后的独立测试确认。
- 沿用原 172 段独立按键与拨杆、20 段长走调参、27 段独立长走及旧 48 段和 A022。独立评测在登记候选权重后执行。数据、既有发布、历史权重、机器人资产和上游源码用作只读输入。
- 本轮用第 43455 轮在相同参考和种子下的表现作对照。单独跑 B 可以评估下一份权重的效果。新增数据和专项采样各自带来多少变化，留给等预算对照确认。

## 2. 在本地工程接入两项能力

### 专项采样

在 `training/fs3_frames.py` 与 `training/fs2_capacity.py` 复用逐帧采集、重置和分批落盘。读取 `frame_schedule.button_slots` 和 `frame_schedule.button_clip_ids`。这两个字段需要实现并验证后才能运行下面的 B 组命令。

- 512 个物理环境中，环境编号 0 至 63 采专项池，64 至 511 采原训练集里的通用动作。各环境仍走 `motion` 分支。两个采集池分别处理首帧、自然结束和提前终止后的续采。
- 专项池先轮到每条原始录制及其镜像，补齐尚未真实采到的区间后再轮换。保留实际选中的片段、帧号、真实转移和终止原因。以每步采样记录复算专项采集比例，并另记世界模型和动作网络从回放抽到的专项样本。
- 物理步 5 毫秒，控制步 20 毫秒，使用固定 4.1 千克背包。每环境回放 512 步，世界模型和动作网络批量各 128，世界模型窗口 8 步，预测展开 16 步，回放比 2。世界模型学习率 `2e-4`，动作和价值网络均为 `5e-5`。观测、奖励、网络、动作映射及随机化沿用上一轮。

### 仿真执行时同步录像

实现可由短程训练和评测共同调用的录像器，使用现有 MuJoCo、图像编码库和本机视频检查工具。训练使用 [采样记录入口](../../training/fs2_capacity.py:128)，单环境评测使用 [闭环物理执行入口](../../evaluation/backpack_rollout.py:21)。在实际下发动作并完成物理积分后，读取**本次运行当前的物理状态**，立即生成画面并写入视频流。终止步取自动重置前记录到的物理状态。

- 每个视频以真实闭环运行中的当前姿态作为左侧画面。需要参考对照时，同步显示当前对齐参考帧作为右侧画面。录像的播放时间用 20 毫秒控制步换算，默认每两个控制步写一帧，另保留初始和终止画面。视频写入流和对应的真实轨迹记录在同一次仿真进程内完成。
- 录像器只读状态。场景视图使用独立的可视化数据，仿真的碰撞、接触、模型推理、参考推进和物理终止遵循原执行路径。验收的视频须来自本轮实际物理执行时的同步记录。现有 `render_episode(...)` 是读完轨迹后的录像生成入口，本轮验收用新的同步入口。
- 给调参评测增加 `--button-index` 读取 28 段显式清单。给评测入口增加 `button-video`，用 `--episodes` 读取准备步骤生成的录像清单，用 `--live-video-dir` 指定输出。每段按清单给出的真实参考单独建单环境，普通时限为该段参考帧数加 50 步。A022 的原入口也接入 `--live-video-dir`，时限沿用 26 秒。录像子任务的报告明确记录对应的训练或独立参考，不混入调参统计。开发时登记一份脚本，按下节时点自动触发录像。
- 每个视频同时保存权重位置、采集者、参考标识、种子、帧率、实际控制步数、原始终止标志和运行日志。收尾后使用 `ffprobe` 检查编码、帧数和时长，并检查首、末画面的状态和对齐时刻。录像失败时，记录具体原因。在同一权重和条件下重新实际执行该段，再同步录制。

## 3. 哪些画面要自动录像

| 时点 | 权重或仿真来源 | 要录的画面 |
| --- | --- | --- |
| 128 轮短程检查 | B 组当前训练采集 | 录一个专项环境的首帧、下发动作和执行结果。遇到实际早停时保留终止与下一次重置画面。以指定环境的真采集为准，报告实际录到了哪些事件 |
| 本轮第 4096 轮快照保存后 | 单环境用该快照重新闭环执行 | B 训练池中 A486 的高、中、低位三段，以及 A423 的走停按键。种子 42，左实测右参考。这是训中效果观察，训练继续使用原进程及优化器 |
| 本轮第 8191 轮快照保存后 | 同一方式重新闭环执行 | 用与第 4096 轮同样的四段和同一种子录制。保留完成或早停的整个有效时段 |
| 登记入选权重后 | 独立物理评测 | 使用原 172 段中的 A484 高、中、低位和 A425 走停按键执行单环境同步录像，另外同步录 A022。录像在独立评测阶段自动启动，固定用种子 42 展示，完整评测保留种子 42 和 43 |

短程训练只录一个真实采集环境。中间、末轮录像另用单环境进程加载快照，避免给 512 个训练环境逐个生成画面。快照通过 `files.json` 与权重文件已经发布来确认可读取，存盘进程与观测进程分别记录。新窗口应将这些步骤串成运行脚本，按时点自动产出录像，以及一份含文件路径和对应报告的索引。用户查看这些文件即可看到本轮结果。

## 4. 准备运行目录与 B 数据

以下命令在新窗口的终端执行。命令只创建本轮独立数据与配置。若所选目录已存在，换一个版本目录继续。

```bash
set -euo pipefail
cd /home/jeir/cyw/SuperMimic_ws/G1_work
export PYTHONPATH="$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export RUN="$PWD/runs/bones-buttons-b-20261126-v1"
P="$PWD/.venv/Supermimic/bin/python"
INIT="$PWD/runs/bones-full-20261126-fs3-frame-v1/formal/checkpoints/iter-043455"

nvidia-smi
free -h
df -h .
test -f "$INIT/actor.pt"
mkdir "$RUN"
mkdir "$RUN"/{data,cache,videos}
cp -a --reflink=auto \
  runs/bones-full-20261126-fs3-frame-v1/cache/{warp-cache,inductor-cache,triton-cache} \
  "$RUN/cache/"

"$P" -B - <<'PY'
import json
import os
from pathlib import Path

from data_tools.fs2_motions import ordered_inputs, records, write_ordered
from training.fs3_data import PREPARED, RELEASE
from training.p4_config import put_json

run = Path(os.environ["RUN"]).resolve()
release = RELEASE / "release"
rows = list(records(release / "button-actions.jsonl"))
donors = {"A480", "A486"}
original = [r for r in rows if r["split"] == "train"]
added = [
    r for r in rows
    if r["split"] == "tuning_validation" and r["actor_uid"] in donors
]
groups = {r["component_id"] for r in added}
takes = {tuple(r["original_take_key"]) for r in added}
added_ids = {r["stable_id"] for r in added}

def affected(row):
    return (
        row["actor_uid"] in donors
        or row["component_id"] in groups
        or tuple(row["original_take_key"]) in takes
    )

for split in ("train", "independent_test", "historical_validation"):
    assert not any(affected(r) for r in records(release / f"{split}.jsonl"))

tuning = [r for r in rows if r["split"] == "tuning_validation" and not affected(r)]
independent = [r for r in rows if r["split"] == "independent_test"]
parked = [
    r for r in records(release / "tuning_validation.jsonl")
    if affected(r) and r["stable_id"] not in added_ids
]
long_tuning = json.loads((release / "tuning_validation_natural_long_walk.json").read_text())
assert len(long_tuning["clips"]) == 20
assert not any(affected(r) for r in long_tuning["clips"])
assert (len(original), len(added), len(tuning), len(independent), len(parked)) == (8, 64, 28, 172, 13)
assert len(takes) == 32
assert sum(r["output_frames"] for r in added) == 12_594

training = original + [r | {"split": "train"} for r in added]
for name, entries in (
    ("tuning-buttons.jsonl", tuning),
    ("parked.jsonl", parked),
):
    with (run / name).open("x") as stream:
        for row in entries:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")

base = ordered_inputs(PREPARED)
extra = [
    {
        "clip_id": r["stable_id"], "path": r["output_path"],
        "frames": r["output_frames"], "fps": 50,
        "category": r["category"], "actor_uid": r["actor_uid"],
    }
    for r in added
]
cfg = json.loads((PREPARED / "config.json").read_text())
assert write_ordered(run / "data/B", cfg, base + extra) == 20_852_939
assert ordered_inputs(run / "data/B")[:len(base)] == base
cfg["profiles"]["multi"].update(
    max_iterations=8192, save_interval=2048, log_interval=128
)
cfg["fs3_collection"] = {
    "batch_iterations": 64,
    "frame_schedule": {
        "seed": 42, "minimum_iterations": 8192, "button_slots": 64,
        "button_clip_ids": [r["stable_id"] for r in training],
    },
}
put_json(run / "data/B/config.json", cfg)
put_json(run / "button-training-B.json", {"button_train": training})

def pick(entries, actor, family):
    row, = [r for r in entries if r["actor_uid"] == actor
            and r["action_family"] == family and not r["is_mirror"]]
    return row

families = ("high_button_under_push", "mid_button_push", "low_button_under_push")
walk_stop = "street_waiting_at_crossroad_button_press_sequence"
put_json(run / "video-training-episodes.json", {
    "seed": 42, "clips": [pick(training, "A486", family) for family in families]
    + [pick(training, "A423", walk_stop)],
})
put_json(run / "video-independent-episodes.json", {
    "seed": 42, "clips": [pick(independent, "A484", family) for family in families]
    + [pick(independent, "A425", walk_stop)],
})
PY

"$P" -B -m data_tools.fs2_motions pack "$RUN/data/B"
```

再用现有复制工具建立短程配置。这个目录与正式配置共享已打包数组。同步录像的专项环境及保存路径应由短程子进程参数或明确的本地配置给定，并由实现写入运行记录。

```bash
"$P" -B - <<'PY'
import json
import os
from pathlib import Path
from training.fs3_data import copy_configuration
from training.p4_config import put_json

run = Path(os.environ["RUN"])
copy_configuration(run / "data/B", run / "data/B-check")
path = run / "data/B-check/config.json"
cfg = json.loads(path.read_text())
cfg["profiles"]["multi"].update(max_iterations=128, save_interval=128, log_interval=32)
cfg["fs3_collection"]["frame_schedule"]["minimum_iterations"] = 128
put_json(path, cfg)
PY
```

## 5. 检查、训练和评测命令

完成第 2 节的代码接入后才运行。短程检查需证实采集池配置确实生效，实际转移共 **65,536 次**，其中专项 **8,192 次**。核对首帧、终止、补采、三组更新和短程同步录像。显存、主机可用内存与磁盘的运行监测沿用本机原有 4、12、40 GiB 余量配置。

```bash
"$P" -B -m training.fs2_measure --observe-system-paging "$RUN" train-B-check \
  "$P" -B -u -m training.fs2_capacity run "$RUN/B-check" \
  --dataset "$RUN/data/B-check" --initialize-from "$INIT" --cache "$RUN/cache"

"$P" -B -m training.fs3_collection \
  "$RUN/B-check" "$RUN/button-training-B.json"
```

正式 B 组固定跑 8192 轮。预期总计 **4,194,304 次控制转移**，专项 **524,288 次**。脚本启动训练后，在第 4096 轮快照出现时按第 3 节同步录像，训练正常到第 8191 轮快照。监测进程同时保存实际 GPU 占用和两项任务的进程退出状态。

```bash
"$P" -B -m training.fs2_measure --observe-system-paging "$RUN" train-B \
  "$P" -B -u -m training.fs2_capacity run "$RUN/B" \
  --dataset "$RUN/data/B" --initialize-from "$INIT" --cache "$RUN/cache"

"$P" -B -m training.fs3_collection \
  "$RUN/B" "$RUN/button-training-B.json"
```

调参对照使用同一片段及同一种子。已保存的上一轮报告可以按稳定标识和条件核对后复用。以下命令展示直接实跑的入口，需要新接入的 `--button-index`。中间、末轮录像使用新实现的同步入口并由总脚本自动调用。

```bash
for checkpoint in iter-004096 iter-008191; do
  for seed in 42 43; do
    "$P" -B -m evaluation.fs3_evaluate \
      "$RUN/eval/tuning-buttons-$checkpoint-$seed" tuning-buttons "$seed" \
      --cache "$RUN/cache" --button-index "$RUN/tuning-buttons.jsonl" \
      "$INIT" "$RUN/B/checkpoints/$checkpoint"

    for suite in tuning a022 old; do
      "$P" -B -m evaluation.fs3_evaluate \
        "$RUN/eval/$suite-$checkpoint-$seed" "$suite" "$seed" \
        --cache "$RUN/cache" "$INIT" "$RUN/B/checkpoints/$checkpoint"
    done
  done
done
```

新窗口完成同步录像入口后，在总脚本中加入以下调用。4096 轮由快照观察进程触发，8191 轮在正式作业结束后立即触发。下面展示共同的调用方式。

```bash
record_training_snapshot() {
  local checkpoint="$1"
  "$P" -B -m training.fs2_measure --observe-system-paging "$RUN" "video-$checkpoint" \
    "$P" -B -u -m evaluation.fs3_evaluate \
    "$RUN/eval/video-$checkpoint" button-video 42 \
    --cache "$RUN/cache" --episodes "$RUN/video-training-episodes.json" \
    --live-video-dir "$RUN/videos/$checkpoint" "$RUN/B/checkpoints/$checkpoint"
}

record_training_snapshot iter-004096
record_training_snapshot iter-008191
```

先在调参集登记候选，保存同片段成对比较、候选的路径和选择依据。保持原长走和旧动作的通过条件。按键比较自然完成、相对骨盆和世界坐标的手腕误差、下蹲深度、参考静止时的停稳比例、收手误差。比较脚踝角加速度和手腕轨迹时保留参考值及其变化幅度。按同一原始录制归拢镜像结果，并给出两种子的差异。

候选登记后，用原 172 段独立按键、27 段独立长走、旧 48 段和 A022 做最后复验。在种子 42 的预定片段上同步录制高、中、低位和走停按键，以及 A022。独立评测结果用于报告此候选的实际表现。另用现有命令复核固定输入输出。

```bash
# PICK 填写登记完毕的候选快照绝对路径
test -f "$PICK/actor.pt"

"$P" -B -m evaluation.fs3_evaluate \
  "$RUN/eval/video-independent-buttons" button-video 42 \
  --cache "$RUN/cache" --episodes "$RUN/video-independent-episodes.json" \
  --live-video-dir "$RUN/videos/independent-buttons" "$PICK"

"$P" -B -m evaluation.fs3_evaluate \
  "$RUN/eval/video-a022" a022 42 --cache "$RUN/cache" \
  --live-video-dir "$RUN/videos/a022" "$PICK"

for seed in 42 43; do
  for suite in test test-buttons; do
    "$P" -B -m evaluation.fs3_evaluate \
      "$RUN/eval/independent-$suite-$seed" "$suite" "$seed" \
      --cache "$RUN/cache" "$PICK"
  done
  "$P" -B -m evaluation.fs3_evaluate \
    "$RUN/eval/exact-old-$seed" old "$seed" --serial \
    --cache "$RUN/cache" "$PICK"
done

"$P" -B -m evaluation.fs3_evaluate \
  "$RUN/eval/exact-a022-43" a022 43 --cache "$RUN/cache" "$PICK"

"$P" -B -m training.fs2_measure --observe-system-paging "$RUN" reload-B \
  "$P" -B -u -m training.fs2_capacity reload "$RUN/reload-B" \
  --initialize-from "$PICK" --cache "$RUN/cache"
```

## 6. 本轮交付

交付 B 组快照、初始化来源、实际训练和更新计数、专项与通用采样结果、逐段和成对评测、独立重载和录像索引。把 **高位、中位、低位、走停按键、A022** 的录像链接直接写入本轮报告。录像在预定的仿真运行中生成，交付时已有文件可播放。若某项指标仍未达预期，记录具体误差、终止和对应快照。

8192 轮作业的逐帧覆盖以实际复算为准。后续如需跑完整 B 包，可复用相同分配，448 个通用环境对 20,835,401 个通用参考帧的理想下限为 46,508 轮。正式作业可设最低 46,508 轮、上限 65,536 轮，按 **20,852,939 个不同参考帧全部有真实控制采样**确认完成。开始新的作业时登记起始权重和新的优化器计数。
