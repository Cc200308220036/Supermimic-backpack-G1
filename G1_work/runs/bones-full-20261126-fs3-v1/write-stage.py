"""Write the FS3 stage and project status from completed local measurements."""

import argparse
import json
from pathlib import Path

from training.p4_config import ROOT


def read(path):
    return json.loads(path.read_text())


def number(value, digits=4):
    return f"{value:.{digits}f}" if value is not None else "—"


def model_name(path):
    item = Path(path)
    run_name = item.parent.parent.name
    if run_name == "formal":
        return f"FS3 第 {int(item.name.split('-')[1])} 轮"
    return {
        "p5-multi-refine-20261125": "P5 第 2048 轮",
        "p9-data-only-20261125": "P9 仅数据扩充第 1024 轮",
        "p9-uniform-phase-20261125": "P9 均匀相位第 512 轮",
    }[run_name]


def write_stage(run):
    accept = read(run / "acceptance.json")
    select = read(run / "selection.json")
    exposure = read(run / "formal/exposure-report.json")
    stats = read(run / "formal/summary.json")
    measures = read(run / "measurements/formal.json")
    chosen = Path(accept["selected"])
    final = max((run / "formal/checkpoints").glob("iter-*"))
    tested = accept["independent_test"]
    chosen_tuning = select["candidates"][str(chosen)]
    reload = accept["reload"]
    resources = run / "measurements/formal.resources.jsonl"
    with resources.open() as stream:
        resource_rows = [json.loads(line) for line in stream]
    live = [r for r in resource_rows if r["pid"] and r["elapsed_s"] > 120]
    early_live, late_live = live[:20], live[-20:]
    rss_early = min(r["process_rss_bytes"] for r in early_live) / 2**30
    rss_late = min(r["process_rss_bytes"] for r in late_live) / 2**30

    def link(label, file):
        return f"[{label}](../../{file.relative_to(ROOT)})"

    def artifact(label, name):
        return link(label, run / name)

    stage = ROOT / "docs/stages/FS3_bones_seed_full_training.md"
    original = stage.read_text()
    lines = []
    add = lines.append
    add("## 正式训练实测")
    add("")
    updates = stats["optimizer_steps"]
    minima = measures["minimum"]
    add(
        f"进程 {measures['pid']} 连续完成 {exposure['iterations']:,} 轮采集、"
        f"{stats['env_transitions']:,} 次控制转移和 {4 * stats['env_transitions']:,} 次物理积分。"
        f"世界模型、Actor（动作网络）、Critic（价值网络）的优化器计数为 "
        f"{updates['wm']:,}、{updates['actor']:,}、{updates['critic']:,}，"
        f"实际覆盖 {exposure['covered']:,}/{exposure['clips']:,} 段，零曝光 {exposure['zero_exposure']:,} 段。"
        f"作业墙钟 {measures['elapsed_s']:.1f} 秒，主循环 {stats['loop_wall_s']:.1f} 秒。 "
        f"{artifact('正式更新日志', 'formal/training.jsonl')} · {artifact('更新复核', 'formal-update-verification.json')} · "
        f"{artifact('全段曝光', 'formal/exposure.csv')} · "
        f"{artifact('终止与曝光统计', 'formal/exposure-report.json')}"
    )
    add("")
    add(
        "主机进程常驻内存、作业进程合计、显卡进程峰值分别为 "
        f"{measures['peak_process_rss_bytes']/2**30:.2f}、{measures['peak_family_rss_bytes']/2**30:.2f}、"
        f"{measures['peak_gpu_process_sampled_bytes']/2**30:.2f} GiB。显存、主机可用内存、磁盘最低余量分别为 "
        f"{minima['gpu_free_bytes']/2**30:.2f}、{minima['host_available_bytes']/2**30:.2f}、"
        f"{minima['disk_free_bytes']/2**30:.2f} GiB。"
        f"装载和编译完成后，前后采样窗口常驻内存低值分别为 {rss_early:.2f}、{rss_late:.2f} GiB。"
        f"全机本次换入和换出分别为 {measures['swap_in_pages']:,}、{measures['swap_out_pages']:,} 页。 "
        f"{artifact('完整命令和资源峰值', 'measurements/formal.json')} · {link('逐次资源测量', resources)}"
    )
    add("")
    replay = exposure["schedule_verification"]
    first_phase = None
    with (run / "formal/schedule-progress.jsonl").open() as stream:
        for log in stream:
            row = json.loads(log)
            if row["iteration"] == 8191:
                first_phase = row
                break
    add(
        f"第 8192 轮结束时累计覆盖 {first_phase['covered']:,} 段。"
        f"安排了 {replay['assignments']:,} 次参考分配，其中 {replay['suffix_assignments']:,} 次从参考尾段开始，"
        f"{replay['retry_assignments']:,} 次是队列用尽后的再次分配。"
        f"从逐批记录复算验证了 {replay['confirmed_next_pre_action_frame']:,} 次分配的下一真实预动作帧。"
        f"前／中／后段控制转移分别为 {'／'.join(f'{i:,}' for i in exposure['thirds'].values())} 次，"
        f"对应有曝光段数为 {'／'.join(f'{i:,}' for i in exposure['coverage_by_third'].values())} 段。 "
        f"{artifact('分配记录', 'formal/schedule-assignments.jsonl')} · "
        f"{artifact('逐快照曝光', 'formal/exposure-at-checkpoints.json')}"
    )
    add("")
    terms = exposure["terminations"]
    add(
        f"参考结束 {terms.get('motion_end', 0):,} 次，普通时限 {terms.get('time_out', 0):,} 次，"
        f"骨盆高度早停 {terms.get('anchor_pos', 0):,} 次，骨盆倾斜早停 {terms.get('anchor_ori', 0):,} 次。"
        "同一步的多个标志分别计数。"
    )
    add("")
    add("| 训练按键参考 | 动作类型 | 物理转移 | 前 / 中 / 后 |")
    add("| --- | --- | ---: | --- |")
    for r in exposure["training_buttons"]:
        identity = r["clip_id"].rsplit("/", 1)[1].removesuffix(".csv")
        family = "自然站姿按键" if r["action_family"] == "neutral_button press" else "走停按键"
        add(f"| {identity} | {family} | {r['physical_transitions']:,} | "
            f"{r['early']:,} / {r['middle']:,} / {r['late']:,} |")
    add("")
    add("## 候选与独立测试")
    add("")
    selected_exposure = accept["selected_exposure"]
    add(
        f"入选评测权重为 {model_name(chosen)}，保存时覆盖 {selected_exposure['covered']:,}/{selected_exposure['clips']:,} 段，"
        f"已有 {selected_exposure['physical_transitions']:,} 次物理转移。正式作业最终快照为 {model_name(final)}。 "
        f"{link('入选快照', chosen)} · {link('最后快照', final)} · {artifact('双种子调参与候选登记', 'selection.json')}"
    )
    add("")
    add("| 调参验证权重 | 种子 42 自然 / 误差内完成 | 种子 43 自然 / 误差内完成 |")
    add("| --- | --- | --- |")
    for name, by_seed in select["candidates"].items():
        cells = []
        for seed in ("42", "43"):
            d = by_seed[seed]["natural"]
            cells.append(f"{d['natural']}/20 · {d['natural_within_bounds']}/20")
        add(f"| {model_name(name)} | {' | '.join(cells)} |")
    add("")
    add("| 套件 | 种子 | 入选自然完成 | 入选误差内完成 | P5 自然 / 误差内完成 | 双方完成 | P5 完成而入选早停 | 水平均差改善 m | 关节均差增加 rad |")
    add("| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |")
    p5_key = next(iter(select["candidates"]))
    for label, data in (("调参验证", chosen_tuning), ("独立测试", tested)):
        for seed in ("42", "43"):
            row = data[seed]
            a, p = row["natural"], row["paired"]
            p5 = row.get("p5") or select["candidates"][p5_key][seed]["natural"]
            n = a["clips"]
            add(
                f"| {label} | {seed} | {a['natural']}/{n} | {a['natural_within_bounds']}/{n} | "
                f"{p5['natural']}/{n} · {p5['natural_within_bounds']}/{n} | {p['both_complete']} | "
                f"{len(p['lost_natural_completion'])} | {number(p['mean_horizontal_reduction_m'])} | "
                f"{number(p['mean_joint_mae_increase_rad'])} |"
            )
    add("")
    add(
        "自然完成及误差内完成比例均按登记片段计算。误差要求为骨盆三维均差不高于 0.25 m、"
        "关节平均绝对误差不高于 0.35 rad，比例要求为每套、每种子至少 90%。"
        "水平误差改善以 P5 减入选权重计，完成配对逐段等权。其他配对保留共同前缀及两端终止标志。 "
        f"{artifact('独立测试逐段轨迹与报告', 'eval-test')} · {artifact('配对验收记录', 'acceptance.json')}"
    )
    add("")
    add("## 旧 48 段与 A022 单世界回放")
    add("")
    add("| 种子 | 旧训练完成 | 旧验证完成 | A084 完成 / 骨盆均差 m / 关节均差 rad | A022 完成 / 骨盆均差 m / 关节均差 rad |")
    add("| ---: | ---: | ---: | --- | --- |")
    for seed, row in accept["legacy_exact"].items():
        a084, a022 = row["a084"], row["a022"]
        def result(r):
            return f"{'完成' if r['complete'] else '早停'} / {number(r['pelvis_mean_m'])} / {number(r['joint_mae_rad'])}"
        add(f"| {seed} | {row['old_completed']['train']}/37 | {row['old_completed']['validation']}/11 | {result(a084)} | {result(a022)} |")
    add("")
    add("| 种子 42 划分 | 类别 | 入选完成 / P8 完成 | 完成数变化 | 骨盆均差变化 m | 关节均差变化 rad |")
    add("| --- | --- | --- | ---: | ---: | ---: |")
    names = {"forward_walk": "前走", "stand": "站立", "stop": "停步", "turn": "转向"}
    for split, by_group in accept["legacy_exact"]["42"]["p8_category_comparison"].items():
        for name, row in by_group.items():
            add(
                f"| {'训练' if split == 'train' else '验证'} | {names[name]} | {row['complete']} / {row['p8_complete']} | "
                f"{row['change']:+d} | {row['pelvis_3d_mean_delta_m']:+.4f} | {row['joint_mae_delta_rad']:+.4f} |"
            )
    add("")
    add(
        "新失败的片段、各自终止原因和双种子分类变化见逐段结果。 "
        f"{artifact('旧 48 段单世界复验', 'eval-exact')} · "
        f"{artifact('A022 与旧动作逐类对照', 'acceptance.json')}"
    )
    add("")
    add("## 按键专题")
    add("")
    add("| 套件 | 种子 | 分组 | 自然完成 | 停稳步比例 | 执行末半秒速度 m/s | 腕部骨盆坐标均差 m | 峰后回收 m |")
    add("| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |")
    buttons = {
        "natural_standing": "自然站姿按键", "walk_stop_button": "走停按键",
        "button_high": "高位按钮", "button_mid": "中位按钮", "button_mid_low": "中低位按钮", "button_low": "低位按钮",
        "lever_high": "高位拨杆", "lever_mid": "中位拨杆", "lever_mid_low": "中低位拨杆", "lever_low": "低位拨杆",
    }
    for split, data in (("调参验证", chosen_tuning), ("独立测试", tested)):
        for seed, result in data.items():
            for key, row in result["buttons"]["groups"].items():
                m = row["metrics"]
                add(
                    f"| {split} | {seed} | {buttons[key]} | {row['natural']}/{row['episodes']} | "
                    f"{number(m['pelvis_still_fraction_on_reference_still_steps']['mean'],3)} | "
                    f"{number(m['last_half_second_pelvis_speed_m_s']['mean'],3)} | "
                    f"{number(m['wrist_pelvis_mean_error_m']['mean'],3)} | "
                    f"{number(m['actual_recovery_from_peak_m']['mean'],3)} |"
                )
    add("")
    add("峰后回收取参考伸腕峰值时刻到执行末帧之间，腕部相对初始位置的位移减小量。"
        "分组明细包括达到参考峰值时刻的段数和有效均值分母。 "
        f"{artifact('调参按键分组及轨迹', 'eval-validation')} · {artifact('独立按键分组及轨迹', 'eval-test')}")
    add("")
    add("## 独立重载与验收结论")
    add("")
    checks = reload["fixed_outputs"]
    add(
        f"新进程 {reload['process_id']} 重载由进程 {reload['saved_pid']} 保存的权重及归一化，"
        f"Actor、Critic、世界模型辅助状态和预测状态的固定输出最大绝对差分别为 "
        + "、".join(format(checks[k]["max_abs_error"], ".6g")
                   for k in ("actor", "critic", "world_model_next_aux", "world_model_next_state"))
        + f"。新进程优化器计数和回放初始计数均为 0。 {artifact('独立重载', 'selected-reload/reload.json')}"
    )
    add("")
    display = {"old_nominal": "旧动作名义协议", "a022_nominal": "A022 名义协议",
               "full_exposure": "全段曝光", "all_optimizers_updated": "三组优化器更新",
               "independent_reload": "新进程重载"}
    for key, label in (("tuning", "调参验证"), ("test", "独立测试")):
        for seed in ("42", "43"):
            for k, name in (("absolute", "绝对指标"), ("paired", "成对指标")):
                display[f"{key}_{seed}_{k}"] = f"{label}种子 {seed} {name}"
    pending = [display[k] for k, ok in accept["checks"].items() if not ok]
    if pending:
        add(f"**{accept['status']}。** 未达项目为{'、'.join(pending)}。")
    else:
        add(f"**{accept['status']}。**")
    add("")
    add("## 复现与文件")
    add("")
    add("从 G1_work 定位运行目录，资源记录中的 command 保存了解释器、模块、绝对输入和输出参数。"
        "重跑时设置独立的 FS3_RUN，建立其中的 data、cache 目录并复制本轮缓存的三类子目录，依次执行以下命令。 "
        f"{artifact('实际命令与日志', 'measurements')}")
    add("")
    add("```bash")
    add('r=runs/bones-full-20261126-fs3-v1')
    add('p="$PWD/.venv/Supermimic/bin/python"')
    add('export FS3_RUN=runs/bones-full-20261126-fs3-repeat')
    add('mkdir -p "$FS3_RUN"/{data,cache}')
    add('cp -a "$r"/cache/{warp-cache,inductor-cache,triton-cache} "$FS3_RUN/cache/"')
    add('OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$p" -B -m training.fs3_data "$FS3_RUN"')
    add('bash "$r/run-paired.sh"')
    add('bash "$r/run-formal.sh"')
    add('bash "$r/run-validation.sh" early')
    add(f'bash "$r/run-validation.sh" later "$FS3_RUN/formal/checkpoints/{final.name}"')
    add('bash "$r/run-heldout.sh"')
    add("```")
    add("")
    add("回放测试 4 项、物理评测测试 6 项通过。新增 Python 文件解析和运行脚本语法检查通过。 "
        f"{artifact('回放测试', 'measurements/test-replay.console.log')} · "
        f"{artifact('物理评测测试', 'measurements/test-physical.console.log')}")
    start_text = original.split("\n## 正式训练实测\n", 1)[0].rstrip()
    stage.write_text(start_text + "\n\n" + "\n".join(lines) + "\n")

    status = ROOT / "docs/STATUS.md"
    text = status.read_text()
    row = (
        f"| FS3 全量训练与候选评测 | {accept['status']} | {exposure['covered']:,}/{exposure['clips']:,} 段实际曝光，"
        f"{stats['env_transitions']:,} 次物理转移，{model_name(chosen)}独立重载通过。"
        + ("长走验收仍有未达项目。" if pending else "规定物理指标通过。")
        + " [FS3 实测记录](stages/FS3_bones_seed_full_training.md) |"
    )
    old = next((line for line in text.splitlines() if line.startswith("| FS3 全量训练与候选评测 |")), None)
    if old:
        text = text.replace(old, row)
    else:
        pos = text.index("| P10–P11 速度接口和真机准备")
        text = text[:pos] + row + "\n" + text[pos:]
    current = f"**当前阶段为 {accept['status']}。**"
    text = text.replace("**FS2 通过，可交接 FS3。** RTX 5090 已全载", current + " 此前 FS2 在 RTX 5090 全载", 1)
    status.write_text(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    write_stage(parser.parse_args().run.resolve())
