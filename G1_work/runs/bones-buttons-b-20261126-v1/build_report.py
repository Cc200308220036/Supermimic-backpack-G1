"""把训练、录像和成对物理评测的实际产物汇总为中文报告。"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import shlex
from statistics import fmean

from button_comparison import _average

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
GIB = 2**30
VIDEOS = {"high_button_under_push":"高位", "mid_button_push":"正中位", "low_button_under_push":"低位",
          "street_waiting_at_crossroad_button_press_sequence":"走停按键"}


def read(path):
    return json.loads(Path(path).read_bytes())


def link(text, path):
    p = Path(path)
    if p.is_absolute():
        import os
        p = Path(os.path.relpath(p, RUN))
    assert (RUN / p).is_file(), p
    return f"[{text}](<{p}>)"


def table(header, rows):
    strings = [[str(v) for v in row] for row in rows]
    assert all(len(row) == len(header) for row in strings)
    lines = ["| " + " | ".join(row) + " |" for row in [header, ["---"]*len(header), *strings]]
    return "\n".join(lines)


def f(value, places=2):
    return "—" if value is None else f"{value:.{places}f}"


def span(d, factor=1, precision=2):
    if d["base"] is None:
        return "—"
    return f(d["base"]*factor, precision) + " → " + f(d["trial"]*factor, precision)


def yes(value):
    return "通过" if value else "未达"


def family_mean(comparison, accept):
    takes = defaultdict(list)
    for row in comparison["paired_clips"]:
        if accept(row):
            takes[tuple(row["take"])].append(row)
    return _average([_average(pairs) for pairs in takes.values()]), sum(map(len,takes.values())), len(takes)


def fmt_reasons(e):
    return "、".join(name for name, flag in e["termination_terms"].items() if flag) or "达到本次采集步数"


def video_rows(directory, rows=None):
    mapping = {r["stable_id"]:VIDEOS[r["action_family"]] for r in rows} if rows else {}
    out = []
    for file in sorted(directory.glob("*.mp4")):
        side = file.with_suffix(".json")
        meta = read(side)
        probe = meta["ffprobe"]
        ep, = meta["episodes"]
        label = mapping.get(ep["clip_id"],"A022")
        assert meta["steps"] == ep["steps"] and probe["codec_name"] == "h264"
        assert int(probe["nb_read_frames"]) == len(meta["frames"])
        out.append([link(label,file), ep["actor_uid"] or "A022", ep["steps"], fmt_reasons(ep),
                    probe["nb_read_frames"], f(float(probe["duration"])), link("运行记录",side)])
    if rows:
        assert len(out) == len(mapping)
    else:
        assert len(out) == 1
    return out


def training_sections():
    sections = []
    split = read(RUN/"split-verification.json")
    sections.extend(["## 数据与采样",
        f"B 组共 {split['train_clips']:,} 段、{split['train_frames']:,} 帧。A480 转入 22 段，A486 转入 42 段，合计 32 条原始录制及镜像，含 24 段按钮、40 段拨杆、12,594 帧。专项池共 {split['button_clips']} 段、{split['button_frames']:,} 帧。13 段同组的其他动作另存。训练与调参、独立测试及历史验证，以及调参与测试之间的采集者、关联组、原始录制三项交集均为空。"
        +link("划分核对","split-verification.json")+" · "+link("逐数组比较","data/B/pack.json"),
        "两次作业均从 43455 轮读取权重及归一化，重新建立优化器与回放。512 个环境使用动作参考，0–63 号采专项，64–511 号采通用动作。动作参考与速度命令占比为 1.0 / 0.0。每环境回放 512 步，回放比为 2，世界模型与动作网络批量各 128。世界模型窗口 8 步，预测展开 16 步。世界模型学习率为 0.0002，动作和价值网络为 0.00005。控制步 20 毫秒，物理步 5 毫秒，背包质量 4.1 千克。"])
    totals, pools, resources = [], [], []
    for job, label in (("B-check","短程"),("B","正式")):
        v = read(RUN/job/"verified.json")
        e = read(RUN/job/"exposure-report.json")
        meas = read(RUN/"measurements"/f"train-{job}.json")
        opt = v["optimizer_steps"]
        totals.append([label,v["iterations"],f"{e['physical_transitions']:,}",
                       f"{e['unique_reference_frames']:,}",f"{e['unsampled_reference_frames']:,}",
                       f"{opt['wm']:,} / {opt['actor']:,} / {opt['critic']:,}",
                       link("训练核对",RUN/job/"verified.json")])
        resources.append([label, f(meas["elapsed_s"],1), f(meas["peak_gpu_process_sampled_bytes"]/GIB),
                          f(meas["peak_family_rss_bytes"]/GIB),
                          *[f(meas["minimum"][k]/GIB) for k in ("gpu_free_bytes","host_available_bytes","disk_free_bytes")],
                          meas["exit_code"]])
        for family,desc in (("button","专项"),("general","通用")):
            p = v["pools"][family]
            samp = [v["replay"][module][family + "_samples"] for module in ("world_model","actor")]
            pools.append([label,desc,f"{p['physical_transitions']:,}",f"{p['covered_clips']:,}/{p['clips']:,}",
                          f"{p['unique_reference_frames']:,}/{p['reference_frames']:,}",
                          f"{p['confirmed_reference_starts']:,}",f"{p['confirmed_resumed_starts']:,}",
                          *(f"{s:,}" for s in samp)])
    sections.extend([table(["作业","轮数","真实控制转移","不同参考帧","剩余参考帧","世界模型 / 动作网络 / 价值网络更新","记录"],totals),
        table(["作业","环境池","真实转移","已采段 / 总段","已采帧 / 总帧","片段首帧启动","早停后续采启动","世界模型回放样本","动作网络回放样本"],pools),
        "真实转移根据每轮执行动作前的参考编号和环境编号复算。世界模型按实际抽中的 8 步窗口首帧计数，动作网络按实际抽中的起始状态计数。同一参考帧重复执行会增加转移数。"
        +" · ".join(link(t,s) for t,s in [("短程逐段采样","B-check/exposure.csv"),("正式逐段采样","B/exposure.csv"),("快照覆盖","B/exposure-at-checkpoints.json")]),
        table(["作业","秒","进程显存峰值 GiB","进程组驻留内存峰值 GiB","显存最小余量 GiB","主机内存最小余量 GiB","磁盘最小余量 GiB","退出码"],resources)])
    short = read(RUN/"videos/short-env-0.json")
    events = Counter(r["event"] for r in short["frames"])
    all_episodes = "。".join(f"{Path(e['clip_id']).stem} 从局部帧 {e['start_frame']} 开始，{e['steps']} 步，{fmt_reasons(e)}" for e in short["episodes"])
    sections.append(f"短程 {short['environment']} 号真实专项环境共执行 {short['steps']} 步。{all_episodes}。录像含 {events['initial']} 个开场、{events['terminal']} 个物理终止和 {events['reset']} 个重置画面。ffprobe 解出 {short['ffprobe']['nb_read_frames']} 帧，时长 {f(float(short['ffprobe']['duration']))} 秒。"
                    +link("短程同步录像","videos/short-env-0.mp4")+" · "+link("逐步动作与姿态","videos/short-env-0.steps.jsonl"))
    check = read(RUN/"B-check/sampling-verification.json")
    formal = read(RUN/"B/sampling-verification.json")
    observed = read(RUN/"B-check/exposure-report.json")["terminations"]
    starts = check["first_replay_states"]
    first_positions = [r["root_position_max_abs_m"] for r in starts]
    sections.extend([f"短程全部环境合计记录自然结束 {observed['motion_end']} 次，高度早停 {observed['anchor_pos']} 次，倾角早停 {observed['anchor_ori']} 次，普通时限 {observed['time_out']} 次。0、1 号专项环境实际首个控制状态均对应参考局部第 0 帧。其骨盆位置各分量最大差为 {max(first_positions):.3g} 米，关节最大差为 {max(r['joint_position_max_abs_rad'] for r in starts):.3g} 弧度。",
            f"物理求解器达到线搜索迭代上限的控制台提示，短程出现 {check['line_search_iteration_messages']:,} 条，正式出现 {formal['line_search_iteration_messages']:,} 条。两次使用相同的仿真参数。"
            +link("短程首帧与实际学习配置","B-check/sampling-verification.json")+" · "+link("正式配置与回放核对","B/sampling-verification.json")])
    for pool, label in (("button","专项"),("general","通用")):
        observed = read(RUN/"B/verified.json")["pools"][pool]
        examples = observed.get("continuation_examples", [])
        if examples:
            r = examples[0]
            sections.append(f"正式{label}池续采实例，{Path(r['clip_id']).stem} 在第 {r['terminal_iteration']} 轮的 {r['terminal_env']} 号环境执行局部帧 {r['last_sampled_local_frame']} 后触发 {', '.join(r['terminal_flags'])}。第 {r['resumed_iteration']} 轮由 {r['resumed_env']} 号环境实采局部帧 {r['resumed_local_frame']}。")
    return sections


def buttons_sections(seeds):
    parts = ["## 独立按键与拨杆", "两次使用同一参考、控制设置和随机种子。所有数值按初始权重 → 候选权重排列。下表误差单位为厘米，停稳为参考水平速度至多每秒 0.10 米时，实测速度也在此范围的控制步比例。先在每条录制内平均镜像，再等权平均各条录制。"]
    rows, counts, fine, links = [], [], [], []
    for seed,summary in seeds.items():
        pairs = read(summary["buttons"])
        full = pairs["overall"]["full"]
        done = [sum(r["full"]["natural_completion"][key] for r in pairs["paired_clips"]) for key in ("base","trial")]
        counts.append([seed,len(pairs["paired_clips"]),len(pairs["by_take"]),f"{done[0]} → {done[1]}",
                       span(full["wrist_world_mean_error_m"],100),span(full["wrist_pelvis_mean_error_m"],100),
                       span(full["wrist_final_error_pelvis_m"],100),span(full["pelvis_still_fraction_on_reference_still_steps"],100)])
        for name, accept in (
                ("高位按钮各方向",lambda r:r["group"]=="button_high"),
                ("正中位正向按键",lambda r:r["action_family"]=="mid_button_push"),
                ("低位按钮各方向",lambda r:r["group"]=="button_low"),
                ("低位下方按键",lambda r:r["action_family"]=="low_button_under_push"),
                ("走停按键",lambda r:r["group"]=="walk_stop_button")):
            values, nclip, ntake = family_mean(pairs, accept)
            m = values["common"]
            rows.append([seed,name,f"{nclip}/{ntake}",span(m["wrist_world_mean_error_m"],100),
                         span(m["wrist_pelvis_mean_error_m"],100),span(m["squat_depth_absolute_error_m"],100),
                         span(m["pelvis_height_error_at_reference_wrist_peak_m"],100),
                         span(m["pelvis_still_fraction_on_reference_still_steps"],100),
                         span(m["wrist_final_error_pelvis_m"],100)])
            if name in ("正中位正向按键","低位按钮各方向"):
                for metric, pct, better in (("相对骨盆腕位",m["wrist_pelvis_mean_error_m"],-1),
                                          ("下蹲深度",m["squat_depth_absolute_error_m"],-1),
                                          ("停稳",m["pelvis_still_fraction_on_reference_still_steps"],1),
                                          ("收手",m["wrist_final_error_pelvis_m"],-1)):
                    delta = pct["delta"]
                    change = "无有效步" if delta is None else "改善" if delta*better > 0.000001 else "退步" if delta*better < -0.000001 else "持平"
                    fine.append((seed,name,metric,change))
        links.append(link(f"种子 {seed} 全部逐段与原始录制",summary["buttons"]))
    repeats = []
    for seed,summary in seeds.items():
        pairs = read(summary["buttons"])
        group = pairs["overall"]["full"]
        repeats.append([seed,span(group["wrist_path_after_first_step_m"],100),
            f(group["reference_wrist_path_after_first_step_m"]["trial"]*100),
            span(group["actual_excursion_at_reference_peak_m"],100),
            f(group["reference_peak_excursion_m"]["trial"]*100),
            span(group["actual_recovery_from_peak_m"],100),
            f(group["reference_recovery_from_peak_m"]["trial"]*100)])
    parts.extend([table(["种子","段","原始录制","自然完成","世界腕位","相对骨盆腕位","末步腕位","停稳 %"],counts),
                  "正中位正向按键对应 mid_button_push。低位合计包括 low_button_over_push、low_button_push 和 low_button_under_push。下蹲深度取首帧骨盆高度减去最低高度，与同段参考深度比较后取绝对值。峰值高度差为参考主动腕最远伸出时的实测骨盆高度减参考高度。下表使用双方共同执行的控制步。",
                  table(["种子","动作","段/原始录制","世界腕位","骨盆腕位","深度绝对误差","峰值高度差","停稳 %","末步腕位"],rows)])
    parts.extend(["腕轨迹均在骨盆坐标系计算，单位为厘米。路程取第一个物理步之后连续点的距离之和，伸手为参考主动腕伸出最远时相对首帧的位置变化，收手为伸手幅度减去末帧相对首帧的位移。",
                  table(["种子","实际路程","候选对应参考路程","实际伸手","参考伸手","实际收手","参考收手"],repeats)])
    for seed in seeds:
        desc = []
        for family in ("正中位正向按键","低位按钮各方向"):
            desc.append(family+"的"+"、".join(metric+change for s,n,metric,change in fine if s==seed and n==family))
        parts.append(f"种子 {seed}，"+"。".join(desc)+"。")
    for seed,summary in seeds.items():
        pairs = read(summary["buttons"])
        for pair in pairs["paired_clips"]:
            full = pair["full"]
            if full["natural_completion"]["base"] == 1 and full["natural_completion"]["trial"] == 0:
                flags = "、".join(k for k,v in pair["flags"]["trial"].items() if v)
                parts.append(f"种子 {seed} 新增早停片段 {Path(pair['clip_id']).stem}。初始权重自然执行 {full['steps']['base']} 步，候选在第 {full['steps']['trial']} 步触发 {flags}。")
    parts.append("逐段文件含全程与共同区间、参考腕轨迹路程、伸手和收手幅度、两份权重的实测值、差值及终止标志。"+" · ".join(links))
    return parts


def walk_table(suite, seeds, order):
    rows = []
    for seed in seeds:
        data = read(RUN/f"pairs-{suite}-walk-{seed}.json")
        for model, label in order:
            values = [d[model] for d in data.values()]
            ankles = [ankle for row in values for ankle in row["ankles"].values()
                      if "pitch_acceleration_p95_rad_s2" in ankle]
            def mean(k):
                return f(fmean(x[k] for x in ankles)) if ankles else "—"
            rows.append([seed,label,f"{sum(r['complete'] for r in values)}/{len(values)}",
                         *[f(100*fmean(r[k] for r in values)) for k in
                           ("pelvis_mean_m","pelvis_horizontal_mean_m","pelvis_horizontal_final_m")],
                         mean("pitch_acceleration_p95_rad_s2"),mean("reference_pitch_acceleration_p95_rad_s2"),
                         f(100*fmean(x["share_of_top_acceleration_near_touchdown"] for x in ankles)) if ankles else "—"])
    return table(["种子","权重轮","自然完成","骨盆三维均差 cm","水平均差 cm","终点水平差 cm",
                  "脚踝角加速度","参考角加速度","急变邻近落脚 %"],rows)


def tuning_sections(sel):
    parts = ["## 候选登记", sel["rule"] + " "+link("候选登记","selection.json")]
    rows, source, metrics = [], [], []
    for model, states in sel["evaluations"].items():
        cp = Path(model).name
        for seed,s in states.items():
            hist = s["history"]
            rows.append([cp,seed,f"{s['buttons']['complete']}/28",f(100*s["buttons"]["wrist_m"]),
                         f"{s['walk']['natural']}/20",s["walk"]["natural_within_bounds"],
                         yes(s["walk"]["absolute_pass"]),yes(s["paired_p5"]["paired_pass"]),yes(hist["old_pass"]),yes(hist["a022_pass"])])
            if s["button_comparison"]:
                comp = read(s["button_comparison"])
                full = comp["overall"]["full"]
                metrics.append([cp,seed,span(full["wrist_world_mean_error_m"],100),span(full["wrist_pelvis_mean_error_m"],100),
                                span(full["squat_depth_absolute_error_m"],100),span(full["pelvis_still_fraction_on_reference_still_steps"],100),
                                span(full["wrist_final_error_pelvis_m"],100)])
                source.append(link(f"{cp} 种子 {seed}",s["button_comparison"]))
    parts.extend([table(["快照","种子","按键完成","骨盆腕位 cm","长走完成","长走误差内完成","绝对要求","与 P5 配对要求","旧 48 段","A022"],rows),
                  table(["快照","种子","世界腕位 cm","骨盆腕位 cm","下蹲深度绝对误差 cm","停稳 %","末步腕位 cm"],metrics),
                  "表内按键成对指标使用每段已执行的全程，逐段文件另列双方共同区间。"+" · ".join(source),
                  "每个快照和两个种子的长走结果如下。骨盆误差取各段实际执行区间的均值，再对所有登记片段等权平均。脚踝俯仰角加速度使用绝对角加速度的第 95 百分位，单位为弧度每平方秒，剔除首尾各 25 帧后对两脚和有足够帧数的片段等权平均。落脚指标为高角加速度样本落在实际接触起点前后两步的比例。",
                  walk_table("tuning",("42","43"),[(Path(m).name,Path(m).name) for m in sel["evaluations"]]),
                  " · ".join(link("调参长走逐段，种子 "+s,f"pairs-tuning-walk-{s}.json") for s in ("42","43"))])
    return parts


def walk_sections(result, sel):
    seeds, trial = result["seeds"], Path(result["selected"])
    init, = [Path(m) for m in sel["evaluations"] if Path(m).name == "iter-043455"]
    parts = ["## 独立长走、旧动作与 A022",
             walk_table("test",seeds,[(init.name,"初始"),(trial.name,"候选")]),
             " · ".join(link("独立长走逐段，种子 "+s,f"pairs-test-walk-{s}.json") for s in seeds)]
    history, ank, checks, failures = [], [], [], []
    for seed,s in seeds.items():
        h,p,w = s["history"],s["paired_p5"],s["walk"]
        pilot,a = h["a084"], h["a022"]
        history.append([seed, f"{h['old_completed']['train']}/37",f"{h['old_completed']['validation']}/11",
                        f(100*pilot["pelvis_mean_m"]),f(pilot["joint_mae_rad"],3),yes(h["old_pass"]),
                        a["steps"],fmt_reasons(a),f(100*a["pelvis_mean_m"]),f(a["joint_mae_rad"],3),yes(h["a022_pass"])])
        for side, label in (("left","左"),("right","右")):
            ankle = s["a022_ankles"]["ankles"][side]
            ank.append([seed,label,f(ankle.get("pitch_acceleration_p95_rad_s2")),
                        f(ankle.get("reference_pitch_acceleration_p95_rad_s2")),
                        f(ankle.get("pitch_acceleration_p95_ratio")),
                        f(ankle.get("share_of_top_acceleration_near_touchdown")),ankle.get("touchdowns","—")])
        checks.append([seed,w["natural"],w["natural_within_bounds"],yes(w["absolute_pass"]),p["both_complete"],
                       p["distinct_components"],len(p["lost_natural_completion"]),
                       f(100*p["mean_horizontal_reduction_m"]) if p["mean_horizontal_reduction_m"] is not None else "—",
                       f(p["mean_joint_mae_increase_rad"],3),yes(p["paired_pass"])])
        names={"completion_loss":"完成数损失","both_completed":"双方完成段数","distinct_components":"来源组数",
               "horizontal_error":"水平误差改善","joint_error":"关节误差增加"}
        reason=[]
        if w["natural"] < 25:
            reason.append(f"长走自然完成 {w['natural']}/27，要求至少 25/27")
        if w["natural_within_bounds"] < 25:
            reason.append(f"长走误差内完成 {w['natural_within_bounds']}/27，要求至少 25/27")
        reason.extend("与 P5 配对的"+names[k] for k,v in p["checks"].items() if not v)
        if not h["old_pass"]:
            reason.append("旧 48 段要求")
        if not h["a022_pass"]:
            reason.append("A022 同一误差界限")
        if reason:
            failures.append("种子 "+seed+"，未达项目为"+"、".join(reason)+"。")
    parts.extend([table(["种子","长走完成 / 27","误差内完成 / 27","绝对要求","与 P5 双方完成","来源组数","P5 完成而候选早停","水平改善 cm","关节均差增加 rad","成对要求"],checks),
            "长走每种子要求自然完成及误差内完成均至少 90%。误差内完成同时要求骨盆均差 ≤25 cm、关节均差 ≤0.35 rad。与现有部署 P5 配对时，完成数损失上限为零，双方自然完成至少 6 对且涉及至少 3 个来源组。平均水平误差改善在种子 42 要求 ≥2 cm，在种子 43 要求 ≥0 cm，关节均差增加要求 ≤0.05 rad。",
            table(["种子","旧训练完成","旧验证完成","首走骨盆 cm","首走关节 rad","旧项","A022 步数","A022 终止","骨盆 cm","关节 rad","A022"],history),
            "旧动作沿用训练 ≥30/37、验证 ≥8/11、首走自然完成且骨盆均差 ≤20 cm、关节均差 ≤0.35 rad。A022 名义条件要求自然完成且骨盆均差 ≤25 cm、关节均差 ≤0.35 rad。种子 43 同时列出按相同界限的结果。",
            table(["种子","A022 踝侧","角加速度第 95 百分位","参考第 95 百分位","实测 / 参考","急变邻近落脚比例","落脚次数"],ank)])
    parts += failures
    parts.append(" · ".join(link("旧项逐段 "+seed,s["history"]["old_report"])+" · "+link("A022 "+seed,s["history"]["a022_report"]) for seed,s in seeds.items()))
    return parts


def repeated_initial(sel):
    initial, = [Path(p) for p in sel["evaluations"] if Path(p).name == "iter-043455"]
    previous = initial.parents[2]
    rows = []
    for suite, folder, title in (("tuning","eval-tuning","调参长走"),("test","eval-test","独立长走"),
                                ("test-buttons","eval-buttons","独立按键")):
        for seed in ("42","43"):
            suffix = Path(f"{suite}-{seed}") / "formal-iter-043455/report.json"
            paths = [previous/folder/suffix, RUN/"eval"/suffix]
            reports = [read(p) for p in paths]
            old, new = reports
            assert old["checkpoint"] == new["checkpoint"] == str(initial)
            assert old["seed"] == new["seed"] and old["physical_startup_context"] == new["physical_startup_context"]
            settings = [read(p.parent.parent/"conditions.json") for p in paths]
            for key in ("physical_step_s","control_step_s","first_reference_frame","robot_xml","seeded_startup_world_copied"):
                assert settings[0][key] == settings[1][key],(suite,seed,key)
            for a,b in zip(old["episodes"], new["episodes"], strict=True):
                assert all(a[k]==b[k] for k in ("clip_id","reference_path","frames","ordinary_limit_control_steps"))
            bounds = [sum(e["complete"] and e["pelvis_mean_m"] <= .25 and e["joint_mae_rad"] <= .35 for e in r["episodes"]) for r in reports]
            duration = len(new["episodes"])
            if suite.endswith("buttons"):
                metric = "相对骨盆腕位 cm"
                m = [100*fmean(e["wrist_pelvis_mean_error_m"] for e in r["episodes"]) for r in reports]
                within = "—"
            else:
                metric = "骨盆三维均差 cm"
                m = [100*fmean(e["pelvis_mean_m"] for e in r["episodes"]) for r in reports]
                within = f"{bounds[0]} → {bounds[1]}"
            rows.append([title,seed,duration,f"{old['complete']} → {new['complete']}",within,metric,
                         f"{f(m[0],3)} → {f(m[1],3)}",link("上一轮",paths[0])+" · "+link("本轮",paths[1])])
    return ["## 初始权重的重复测量",
            "第 43455 轮初始权重在本轮重新执行。表中顺序为上一轮 → 本轮，两次的参考、时限、种子、物理步、控制步、参考首帧、机器人文件和已记录的启动物理上下文一致。各项误差按段等权。两次长走调参中各有 20 段自然完成，两个种子在误差内完成段数均由 1 变为 0。重复测量差异的具体原因尚未确定。候选排序和本轮逐段对照均使用本轮实测。",
            "上一轮唯一落在长走调参误差范围的 A120 inj_torso_walk_180_R_002，两个种子均执行 1,026 步。其骨盆均差在种子 42 由 13.237 增至 25.448 cm，在种子 43 由 21.125 增至 27.923 cm。两次执行的初始姿态、首动作、首个关节目标和参考帧一致。首控制步积分后广义坐标最大差分别为 2.98×10⁻⁸ 和 1.49×10⁻⁸，动作首次出现差异为第 6 步和第 3 步。",
            table(["动作","种子","段数","自然完成","长走误差内完成","指标","上一轮 → 本轮","原始报告"],rows)]


def commands_and_reload(result):
    v = result["reload"]
    rows = [[name, " × ".join(map(str,x["shape"])),f"{x['max_abs_error']:.8g}"] for name,x in v["fixed_outputs"].items()]
    commands = []
    for path in sorted((RUN/"measurements").glob("*.json")):
        m = read(path)
        cmd = m.get("command")
        if cmd:
            commands.append((path.stem,m.get("exit_code"),shlex.join(cmd)))
    return ["## 新进程固定输入复验",
            f"保存进程 {v['saved_pid']}，重载进程 {v['process_id']}。权重与归一化重载后，回放含 {v['new_replay_transitions']} 个转移，三组优化器初始计数分别为 "+"/".join(str(v["new_optimizer_steps"][k]) for k in ("wm","actor","critic"))+"。"+link("重载原始记录","reload-B/reload.json"),
            table(["输出","形状","最大绝对差"],rows),
            "## 实际命令与退出状态",
            "在工程根目录设置如下环境。下列准备文件保存了手册对应的实际执行内容。脚本按轮数启动训练和单环境录像，并在登记候选后启动独立测试。",
            '\n'.join(["```sh",f"cd {ROOT}",'export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1',
              f'export RUN="{RUN}"','P="$PWD/.venv/Supermimic/bin/python"',
              '"$P" -B "$RUN/prepare_lists.py"','"$P" -B -m data_tools.fs2_motions pack "$RUN/data/B"',
              '"$P" -B "$RUN/prepare_short.py"','"$P" -B "$RUN/verify_splits.py"','```']),
            link("自动运行脚本","run_b.py")+" · "+link("逐段分析与候选选择","results_b.py")+" · "+link("报告脚本","build_report.py"),
            "<details><summary>训练、录像、评测和重载进程的实际命令</summary>\n\n"
            +"\n\n".join(f"**{label}**，退出码 {code}\n\n```sh\n{cmd}\n```" for label,code,cmd in commands)
            +"\n\n</details>"]


def main():
    sel = read(RUN/"selection.json")
    result = read(RUN/"independent-results.json")
    assert sel["selected"] == result["selected"]
    name = Path(result["selected"]).name
    sections = ["# G1 背包机器人 B 组实测",f"本轮 B 组选定第 {int(name.split('-')[-1])} 轮动作网络。"
                +link("入选 actor.pt",sel["actor"])+ " · "+link("独立评测数据","independent-results.json")]
    a022_tune = sel["evaluations"][result["selected"]]["42"]["history"]["a022"]["pelvis_mean_m"]
    a022_final = result["seeds"]["42"]["history"]["a022"]["pelvis_mean_m"]
    sections.append(f"低位按钮的下蹲深度在两个种子上都更接近参考，独立按键与拨杆整体的相对骨盆腕位误差在两个种子上都增大。独立长走两个种子各有 1/27 段达到误差要求，自然完成分别为 27/27 和 26/27。名义种子 42 的 A022 骨盆均差在调参单环境执行中为 {100*a022_tune:.2f} cm，独立单环境复测为 {100*a022_final:.2f} cm，规定上限为 25 cm。")
    rows = read(RUN/"video-independent-episodes.json")["clips"]
    videos = video_rows(RUN/"videos/independent-buttons",rows) + video_rows(RUN/"videos/a022")
    sections += ["## 候选同步录像",
        "种子 42。左侧为当步物理姿态，右侧为同一时刻对齐的参考。每段在实际单环境闭环执行时写入，包含开场和终止画面。运行记录含权重、片段、完整终止标志、每帧时刻及 ffprobe 结果。四段按键展示使用独立单环境重新执行。172 段统计使用完整清单的批量物理执行，每种子每段只计一次。A022 的种子 42 数值和录像来自同一次单环境执行。",
        table(["录像","采集者","控制步","终止","编码帧数","视频秒数","元数据"],videos),
        link("全部 14 段录像与物理记录、首末画面及编码核对","video-index.json")]
    sections += training_sections() + tuning_sections(sel) + buttons_sections(result["seeds"]) + walk_sections(result,sel)
    training = read(RUN/"video-training-episodes.json")["clips"]
    for step in (4096,8191):
        cp = f"iter-{step:06d}"
        sections += [f"### 第 {step} 轮训练参考录像",table(["录像","采集者","控制步","终止","编码帧数","视频秒数","元数据"],video_rows(RUN/"videos"/cp,training))]
    sections += repeated_initial(sel) + commands_and_reload(result)
    contents = "\n\n".join(sections).replace("；","。") + "\n"
    (RUN/"REPORT.md").write_text(contents)


if __name__ == "__main__":
    main()
