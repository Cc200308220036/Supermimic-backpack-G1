"""预检分级拦截、并行提示、实时线程冲突与核负载检查测试。"""

import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from velocity_deployment import preflight


def make_stat(comm="python", *, policy=0, rt_prio=0):
    fields = ["S"] + ["0"] * 36 + [str(rt_prio), str(policy), "0"]
    return f"100 ({comm}) " + " ".join(fields)


def add_proc(
    proc_root,
    pid,
    args,
    *,
    ppid=1,
    cpus="0-13",
    tasks=None,
):
    pdir = proc_root / str(pid)
    pdir.mkdir(parents=True)
    (pdir / "cmdline").write_bytes("\0".join(args).encode() + (b"\0" if args else b""))
    (pdir / "status").write_text(f"Name:\tproc\nPPid:\t{ppid}\nCpus_allowed_list:\t{cpus}\n")
    task_entries = tasks if tasks is not None else [(pid, "proc", 0, 0, cpus)]
    for tid, comm, policy, rt_prio, tcpus in task_entries:
        tdir = pdir / "task" / str(tid)
        tdir.mkdir(parents=True)
        (tdir / "stat").write_text(make_stat(comm, policy=policy, rt_prio=rt_prio))
        (tdir / "status").write_text(f"Name:\t{comm}\nCpus_allowed_list:\t{tcpus}\n")


def setup_cpus(sys_cpu_root, governor="performance"):
    for cpu in preflight.CPUS:
        gov = sys_cpu_root / f"cpu{cpu}/cpufreq/scaling_governor"
        gov.parent.mkdir(parents=True)
        gov.write_text(governor + "\n")


def cpu_samples(busy_ratio=0.10):
    before = {cpu: (1000, 900) for cpu in preflight.CPUS}
    idle_delta = round(1000 * (1.0 - busy_ratio))
    after = {cpu: (2000, 900 + idle_delta) for cpu in preflight.CPUS}
    return [before, after]


class PreflightChecks(unittest.TestCase):
    def test_allows_benign_parallel_services_and_os_rt_daemons(self):
        with TemporaryDirectory() as tmp:
            proc_root = Path(tmp) / "proc"
            sys_root = Path(tmp) / "cpu"
            proc_root.mkdir()
            setup_cpus(sys_root)
            add_proc(proc_root, 100, ["python", "preflight.py"], ppid=99)
            add_proc(proc_root, 99, ["bash", "./run_velocity.sh"], ppid=1)
            add_proc(
                proc_root,
                201,
                ["/home/jeir/src/agent-harness/.pixi/envs/backpack/bin/python", "-m", "hpr_bp_web"],
                cpus="0-13",
            )
            add_proc(
                proc_root,
                202,
                ["/home/jeir/src/agent-harness/.pixi/envs/backpack/bin/process-compose", "up"],
                cpus="0-2,6-7,9-12",
            )
            add_proc(
                proc_root,
                203,
                ["/home/jeir/maoning/.venv-edgellm/bin/python", "trtedge", "serve"],
                cpus="0-13",
            )
            # 系统常驻音频与 rtkit 守护进程不应误拦截。
            add_proc(
                proc_root,
                204,
                ["/usr/bin/pipewire"],
                tasks=[(204, "pw-data-loop", 2, 20, "0-13")],
            )
            add_proc(
                proc_root,
                205,
                ["/usr/libexec/rtkit-daemon"],
                tasks=[(205, "rtkit-daemon", 2, 99, "0-13")],
            )
            # 查看控机脚本的只读工具不应误判为控机冲突。
            add_proc(proc_root, 206, ["cat", "/home/jeir/Harness-button/middle_remote.py"])
            # 绑定在非部署核上的其他实时线程不应冲突。
            add_proc(
                proc_root,
                207,
                ["/usr/local/bin/other_rt_worker"],
                cpus="0-2",
                tasks=[(207, "worker", 1, 50, "0-2")],
            )

            stderr = io.StringIO()
            with patch.object(preflight, "samples", side_effect=cpu_samples(0.15)), patch(
                "sys.stderr", stderr
            ):
                preflight.check(proc_root=proc_root, sys_cpu_root=sys_root, sample_interval=0, self_pid=100)
            output = stderr.getvalue()
            self.assertIn("agent-harness", output)
            self.assertIn("trtedge", output)
            self.assertIn("不拦截", output)

    def test_blocks_hard_motor_controllers(self):
        cases = (
            [
                "sudo",
                "-n",
                "prlimit",
                "--rtprio=32:32",
                "/home/jeir/src/agent-harness/.pixi/envs/backpack/bin/python",
                "-B",
                "/home/jeir/chenyiwei/Supermimic_ws/Harness-button-soft-pd/middle_soft_pd.py",
                "--execute",
            ],
            ["python", "-B", "-m", "velocity-deployment.live", "--execute"],
            ["python", "-m", "standing_handover.robot_runtime", "--restore-locked"],
            ["python", "-m", "hpr_bp_g1.adapters.arm_cli", "--no-motion"],
        )
        for cmd in cases:
            with self.subTest(cmd=cmd), TemporaryDirectory() as tmp:
                proc_root = Path(tmp) / "proc"
                sys_root = Path(tmp) / "cpu"
                proc_root.mkdir()
                setup_cpus(sys_root)
                add_proc(proc_root, 100, ["python", "preflight.py"], ppid=1)
                add_proc(proc_root, 301, cmd, cpus="3-5,8,13")
                with patch.object(preflight, "samples", side_effect=cpu_samples(0.05)):
                    faults, _ = preflight.inspect(
                        proc_root=proc_root, sys_cpu_root=sys_root, sample_interval=0, self_pid=100
                    )
                self.assertTrue(any("底层控机进程 301" in msg for msg in faults), faults)

    def test_blocks_overlapping_non_system_rt_thread(self):
        with TemporaryDirectory() as tmp:
            proc_root = Path(tmp) / "proc"
            sys_root = Path(tmp) / "cpu"
            proc_root.mkdir()
            setup_cpus(sys_root)
            add_proc(proc_root, 100, ["python", "preflight.py"], ppid=1)
            add_proc(
                proc_root,
                401,
                ["/home/jeir/custom/rt_controller"],
                cpus="0-13",
                tasks=[(401, "ctrl (loop)", 1, 31, "8,13")],
            )
            with patch.object(preflight, "samples", side_effect=cpu_samples(0.05)):
                faults, _ = preflight.inspect(
                    proc_root=proc_root, sys_cpu_root=sys_root, sample_interval=0, self_pid=100
                )
            self.assertTrue(any("实时线程" in msg and "SCHED_FIFO 31" in msg for msg in faults), faults)

    def test_blocks_non_performance_governor_and_high_busy(self):
        with TemporaryDirectory() as tmp:
            proc_root = Path(tmp) / "proc"
            sys_root = Path(tmp) / "cpu"
            proc_root.mkdir()
            setup_cpus(sys_root, governor="schedutil")
            add_proc(proc_root, 100, ["python", "preflight.py"], ppid=1)
            with patch.object(preflight, "samples", side_effect=cpu_samples(0.85)):
                faults, _ = preflight.inspect(
                    proc_root=proc_root, sys_cpu_root=sys_root, sample_interval=0, self_pid=100
                )
            self.assertTrue(any("调频为 schedutil" in msg for msg in faults), faults)
            self.assertTrue(any("85.0%" in msg for msg in faults), faults)
