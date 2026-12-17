"""随速度模型保存实际训练参数、所选权重和逐阶段的速度指令设置。"""

import json
import os
import shlex
import sys
from pathlib import Path


def command_description(cfg):
  if cfg.get("expanded_design"):
    text = "扩充动作库，自然参考分层抽样，低速按阶段匹配示范。"
    if cfg.get("balance_steady_sources"):
      text += "0.25～0.40 米/秒外部恒速直行，两套示范同时合适时按 BONES-SEED 与 LAFAN1 二比一选来源，再按速度与脚部误差选帧。"
    if cfg.get("train_shared_decoder"):
      text += "动作网络联合训练速度编码器与共享解码器，沿用父权重的动作跟踪编码器和动作侧归一化统计。"
    elif cfg.get("velocity_encoder_only"):
      text += "动作网络仅更新速度编码器，保留父权重的动作编码器、解码器与动作分支归一化统计。"
    if cfg["expanded_phase"] == "palm":
      return (text + "走停、组合与长指令分别占40%、30%、30%。专门慢走分站姿起步和从0.30降速，"
              + f"目标75%精确取0.15米/秒，其余在0.15至0.20间采样。手掌朝向奖励系数{cfg['palm_weight']}。")
    if cfg["expanded_phase"] == "wrist-heading":
      return text + "部署站姿保持1.5秒，再用1秒加速；站立损失中双腕转角单列25%。沿用手臂阶段指令抽样，前500轮逐渐加入整段航向与机体横移目标。"
    if cfg["expanded_phase"] == "arms":
      if cfg.get("standing_pose"):
        text += "外部重置按25%抽取部署站姿，静止一秒后用一秒加至低速；分别监督站姿和自然起步手臂角。"
      return text + "走停、组合、长直行分别占50%、30%、20%。"
    return (
      text
      + f"走停、组合、长直行分别占40%、30%、30%。整段航向与横移目标；下探档位 {cfg['low_speed']} 米/秒。"
    )
  if cfg.get("mixed_navigation"):
    description = "外部指令按步数约 50% 走停、30% 组合、20% 连续 10～20 秒直行。前进上限 2.0 米/秒。参考与外部指令各约一半，匹配成功的外部样本参与编码对齐。"
    if cfg.get("straight_heading_weight"):
      description += f" 外部正向直行达到 0.15 米/秒时，每连续 25 步比较首尾航向，角度尺度 0.05 弧度，权重 {cfg['straight_heading_weight']}。"
    return description
  if cfg.get("navigation_commands"):
    match = (
      "外部指令匹配动作示范。"
      if cfg.get("external_motion_manifest")
      else "外部指令按速度回报训练。"
    )
    return "参考与外部指令各约一半；外部指令使用 5 秒走停曲线。" + match
  if cfg.get("velocity_distillation"):
    return "以参考动作提取速度指令，联训动作跟踪与速度蒸馏。"
  return "参考速度和外部随机速度各约一半；外部指令在周期中保持，使用速度跟踪回报。"


def parent_history(parent, archive):
  if parent is None:
    return []
  meta_file = parent / "metadata.json"
  meta = json.loads(meta_file.read_text()) if meta_file.is_file() else {}
  if archive:
    history = json.loads(Path(archive).read_text())
    if not history or Path(history[-1]["checkpoint"]).resolve() != parent.resolve():
      raise ValueError("所选权重与上游训练记录末项不同")
    if meta.get("training_history") and meta["training_history"] != history:
      raise ValueError("随模型保存的历程与输入记录不同")
    for before, after in zip(history[:-1], history[1:], strict=True):
      if (
        before["checkpoint"] != after["parent"]
        or before["total_steps"] != after["initial_step"]
      ):
        raise ValueError("上游训练记录的相邻阶段不连续")
    if history[-1]["total_steps"] != meta["initial_step"] + meta.get(
      "training_steps", meta.get("continuation_steps", 0)
    ):
      raise ValueError("上游训练记录与保存点累计轮数不同")
    return history
  if meta.get("training_history"):
    return meta["training_history"]
  # Older checkpoints may only have a path and a runner configuration.
  previous = meta.get("initialize_from")
  inherited = parent_history(Path(previous), None) if previous else []
  cfg = meta.get("runner", {})
  completed = meta.get("training_steps", meta.get("continuation_steps"))
  initial = meta.get("initial_step")
  return [
    *inherited,
    dict(
      name=cfg.get("run_name") or parent.name,
      parent=previous,
      checkpoint=str(parent),
      initial_step=initial,
      steps=completed,
      planned_steps=cfg.get("max_iterations"),
      total_steps=initial + completed
      if initial is not None and completed is not None
      else None,
      commands=command_description(cfg) if cfg else "该保存点未记录指令设置。",
      argv=None,
      cwd=None,
      evidence="历史保存点元数据，缺少原始启动参数",
    ),
  ]


def current_stage(cfg, parent, initial, log_dir):
  launcher = os.environ.get("SUPERMIMIC_STAGE_SCRIPT")
  launcher_text = Path(launcher).read_text() if launcher else None
  if launcher:
    with (log_dir / ("启动脚本" + Path(launcher).suffix)).open("x") as f:
      f.write(launcher_text)
  sampler = None
  if cfg.get("navigation_commands"):
    sampler = (
      Path(__file__).resolve().parents[1] / "tasks/navigation_commands.py"
    ).read_text()
    with (log_dir / "速度指令采样.py").open("x") as f:
      f.write(sampler)
  return dict(
    name=cfg["run_name"] or log_dir.name,
    parent=str(parent) if parent else None,
    checkpoint=None,
    initial_step=initial,
    steps=0,
    planned_steps=cfg["max_iterations"],
    total_steps=initial,
    commands=command_description(cfg),
    argv=list(sys.orig_argv),
    cwd=str(Path.cwd()),
    launcher=launcher,
    launcher_text=launcher_text,
    sampler_source=sampler,
    environment={
      k: os.environ[k]
      for k in ("PYTHONPATH", "MUJOCO_GL", "WANDB_MODE")
      if k in os.environ
    },
    evidence="本次训练进程启动参数",
  )


def _options(argv):
  options = {}
  for i, arg in enumerate(argv):
    if arg.startswith("--"):
      key, sep, value = arg.partition("=")
      if not sep and i + 1 < len(argv) and not argv[i + 1].startswith("--"):
        value = argv[i + 1]
      options[key] = value
  return options


def history_markdown(history):
  lines = [
    "# 训练历程",
    "",
    "依次列出实际继承的权重。选取的轮数与原训练计划分别记录。",
    "",
  ]
  for i, row in enumerate(history, 1):
    lines.extend(
      [
        f"## {i}. {row['name']}",
        "",
        row["commands"],
        "",
        f"- 本阶段已选取 {row['steps']} 轮，原计划 {row['planned_steps']} 轮，累计 {row['total_steps']} 轮。",
        f"- 起点 `{row['parent'] or '从头训练'}`",
        f"- 保存点 `{row['checkpoint'] or '本次启动时尚未保存'}`",
        f"- 参数来源：{row['evidence']}",
        "",
      ]
    )
    if row.get("argv"):
      if i > 1 and history[i - 2].get("argv"):
        before, after = _options(history[i - 2]["argv"]), _options(row["argv"])
        changes = sorted(
          k for k in before.keys() | after.keys() if before.get(k) != after.get(k)
        )
        if changes:
          lines.extend(["与上阶段相比，本次命令行参数的变化如下。", ""])
          for key in changes:
            lines.append(
              f"- `{key}`　`{before.get(key, '未显式设置')}` → `{after.get(key, '未显式设置')}`"
            )
          lines.append("")
      lines.append("```bash")
      if row.get("cwd"):
        lines.append("cd " + shlex.quote(row["cwd"]))
      for k, v in row.get("environment", {}).items():
        lines.append("export " + k + "=" + shlex.quote(v))
      lines.extend([shlex.join(row["argv"]), "```", ""])
  return "\n".join(lines)


def write_history(path, history):
  with path.open("x") as f:
    f.write(history_markdown(history))


if __name__ == "__main__":
  import argparse

  import onnx

  parser = argparse.ArgumentParser(description="读取导出模型内的逐阶段训练历程")
  parser.add_argument("model", type=Path)
  model = onnx.load(str(parser.parse_args().model), load_external_data=False)
  record = next(
    (p.value for p in model.metadata_props if p.key == "training_history"), None
  )
  if record is None:
    parser.exit(1, "这份模型未写入训练历程。\n")
  print(history_markdown(json.loads(record)))
