"""启动前分级检查控机互斥、实时线程冲突、核心负载与调频状态。"""

import os
from pathlib import Path
import sys
from time import sleep

CPUS = (3, 4, 5, 8, 13)
CPU_SET = frozenset(CPUS)

# 会直接竞争底层电机控制权（rt/lowcmd 或 MotionSwitcher）的硬互斥进程。
HARD_CONFLICTS = (
    "velocity-deployment.live",
    "velocity_deployment.live",
    "button_deployment",
    "button-deployment",
    "standing_handover",
    "middle_remote.py",
    "middle_soft_pd.py",
    "middle_palm.py",
    "motion_deploy.py",
    "motion_sequence.py",
    "deploy_real_g1.py",
    "g1_deploy_onnx_ref",
)

# 允许并行运行的业务进程关键字：仅做透明提示，不强制拦截。
PARALLEL_NOTICES = (
    "agent-harness",
    "dimos",
    "gr00t",
    "rgb_recognition",
    "trtedge",
    "process-compose",
)

# 仅读取/查看文件的常规工具，避免误判为控机进程。
READONLY_TOOLS = frozenset(
    {
        "awk",
        "cat",
        "egrep",
        "fgrep",
        "grep",
        "head",
        "less",
        "more",
        "nano",
        "nvim",
        "rg",
        "sed",
        "tail",
        "vi",
        "vim",
    }
)

# Ubuntu / Jetson 桌面与系统默认常驻的音频与 RTKit 守护进程。
RT_SYSTEM_DAEMONS = frozenset(
    {
        "pipewire",
        "pipewire-pulse",
        "pulseaudio",
        "rtkit-daemon",
        "wireplumber",
    }
)

RT_POLICY_NAMES = {1: "SCHED_FIFO", 2: "SCHED_RR"}
RT_PRIO_THRESHOLD = 20
MAX_BUSY_RATIO = 0.80


def parse_cpu_list(text):
    cpus = set()
    for part in text.strip().split(","):
        if not part:
            continue
        if "-" in part:
            start, end = part.split("-", 1)
            cpus.update(range(int(start), int(end) + 1))
        else:
            cpus.add(int(part))
    return cpus


def read_status_fields(status_path):
    fields = {}
    try:
        for line in status_path.read_text(errors="replace").splitlines():
            if ":" in line:
                key, value = line.split(":", 1)
                fields[key.strip()] = value.strip()
    except (FileNotFoundError, PermissionError, ProcessLookupError, OSError):
        pass
    return fields


def ancestor_pids(proc_root, pid):
    seen = set()
    current = pid
    while current > 1 and current not in seen:
        seen.add(current)
        ppid = read_status_fields(proc_root / str(current) / "status").get("PPid")
        if not ppid or not ppid.isdigit():
            break
        current = int(ppid)
    return seen


def format_command(args, limit=140):
    text = " ".join(arg for arg in args if arg)
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def is_hard_conflict(args):
    if not args:
        return False
    executable = Path(args[0]).name.lower()
    if executable in READONLY_TOOLS:
        return False
    cmdline = " ".join(args).lower()
    if any(word in cmdline for word in HARD_CONFLICTS):
        return True
    if "arm_cli" in cmdline and "--no-motion" in cmdline:
        return True
    return False


def is_parallel_notice(args):
    if not args:
        return False
    executable = Path(args[0]).name.lower()
    if executable in READONLY_TOOLS:
        return False
    cmdline = " ".join(args).lower()
    return any(word in cmdline for word in PARALLEL_NOTICES)


def find_rt_overlap(proc, fallback_cpus):
    """检查进程下是否有与实时核重叠的实时调度线程（SCHED_FIFO/SCHED_RR）。"""
    task_dir = proc / "task"
    try:
        entries = list(task_dir.iterdir())
    except (FileNotFoundError, PermissionError, ProcessLookupError, OSError):
        return None
    highest = None
    for task in entries:
        if not task.name.isdigit():
            continue
        try:
            stat_text = (task / "stat").read_text(errors="replace")
        except (FileNotFoundError, PermissionError, ProcessLookupError, OSError):
            continue
        close = stat_text.rfind(")")
        if close < 0:
            continue
        rest = stat_text[close + 2 :].split()
        if len(rest) <= 38:
            continue
        try:
            rt_prio = int(rest[37])
            policy = int(rest[38])
        except ValueError:
            continue
        if policy not in RT_POLICY_NAMES or rt_prio < RT_PRIO_THRESHOLD:
            continue
        task_status = read_status_fields(task / "status")
        cpu_text = task_status.get("Cpus_allowed_list") or fallback_cpus
        try:
            allowed = parse_cpu_list(cpu_text) if cpu_text else set()
        except ValueError:
            allowed = set()
        overlap = sorted(allowed & CPU_SET)
        if not overlap:
            continue
        if highest is None or rt_prio > highest[1]:
            highest = (RT_POLICY_NAMES[policy], rt_prio, cpu_text or "未知")
    return highest


def samples(proc_root=Path("/proc")):
    values = {}
    for row in (proc_root / "stat").read_text().splitlines():
        name, *counts = row.split()
        if name.startswith("cpu") and name[3:].isdigit():
            fields = list(map(int, counts[:8]))
            values[int(name[3:])] = (sum(fields), fields[3] + fields[4])
    return values


def inspect(
    *,
    proc_root=Path("/proc"),
    sys_cpu_root=Path("/sys/devices/system/cpu"),
    sample_interval=1.0,
    self_pid=None,
):
    faults = []
    notices = []
    skip_pids = ancestor_pids(proc_root, os.getpid() if self_pid is None else self_pid)

    for proc in sorted(proc_root.iterdir(), key=lambda p: int(p.name) if p.name.isdigit() else -1):
        if not proc.name.isdigit() or int(proc.name) in skip_pids:
            continue
        try:
            raw = (proc / "cmdline").read_bytes()
        except (FileNotFoundError, PermissionError, ProcessLookupError, OSError):
            continue
        args = [part for part in raw.decode(errors="replace").split("\0") if part]
        if not args:
            continue
        summary = format_command(args)
        status = read_status_fields(proc / "status")
        cpu_list = status.get("Cpus_allowed_list", "未知")

        if is_hard_conflict(args):
            faults.append(f"底层控机进程 {proc.name} 与部署冲突：{summary}")
            continue

        executable = Path(args[0]).name.lower()
        if executable not in RT_SYSTEM_DAEMONS:
            rt_hit = find_rt_overlap(proc, cpu_list)
            if rt_hit is not None:
                policy_name, rt_prio, rt_cpus = rt_hit
                faults.append(
                    f"进程 {proc.name} 存在实时线程（{policy_name} {rt_prio}，核 {rt_cpus}）"
                    f"与部署实时核 {list(CPUS)} 重叠：{summary}"
                )
                continue

        if is_parallel_notice(args):
            notices.append(f"  - 进程 {proc.name}（允许核 {cpu_list}）：{summary}")

    before = samples(proc_root)
    if sample_interval > 0:
        sleep(sample_interval)
    after = samples(proc_root)

    for cpu in CPUS:
        gov = sys_cpu_root / f"cpu{cpu}/cpufreq/scaling_governor"
        if cpu not in after or not gov.exists():
            faults.append(f"CPU {cpu} 缺少在线状态或调频信息")
            continue
        governor = gov.read_text().strip()
        if governor != "performance":
            faults.append(f"CPU {cpu} 调频为 {governor}，请核对性能模式")
        total = after[cpu][0] - before[cpu][0]
        if total <= 0:
            faults.append(f"CPU {cpu} 采样期间计数异常")
            continue
        busy = 1.0 - (after[cpu][1] - before[cpu][1]) / total
        if busy > MAX_BUSY_RATIO:
            faults.append(f"CPU {cpu} 采样期间忙碌占比 {busy * 100:.1f}%，超过 80% 上限")

    return faults, notices


def check(
    *,
    proc_root=Path("/proc"),
    sys_cpu_root=Path("/sys/devices/system/cpu"),
    sample_interval=1.0,
    self_pid=None,
):
    faults, notices = inspect(
        proc_root=proc_root,
        sys_cpu_root=sys_cpu_root,
        sample_interval=sample_interval,
        self_pid=self_pid,
    )
    if notices:
        print(
            "提示：检测到以下普通并行业务进程（不拦截，将以实时核负载与 12 秒只读预检实测为准）：",
            file=sys.stderr,
        )
        for item in notices:
            print(item, file=sys.stderr)
    if faults:
        raise SystemExit("\n".join(faults))


if __name__ == "__main__":
    check()
