"""Record host and graphics resources while a capacity phase runs."""

import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
from time import monotonic, sleep

from training.p4_config import ROOT, put_json

GIB = 2**30
RESERVES = {"host_available_bytes": 12 * GIB, "gpu_free_bytes": 4 * GIB,
            "disk_free_bytes": 40 * GIB}


def query(*args):
    return subprocess.check_output(args, text=True, timeout=5)


def memory_fields(path):
    return {line.split(":")[0]: int(line.split()[1]) * 1024
            for line in path.read_text().splitlines() if line.endswith(" kB")}


def resources(root, pid, start):
    proc = Path("/proc")
    mem = memory_fields(proc / "meminfo")
    vm = dict(line.split() for line in (proc / "vmstat").read_text().splitlines())
    gpu_free = int(query("nvidia-smi", "--query-gpu=memory.free",
                         "--format=csv,noheader,nounits").strip()) * 2**20
    apps = [line.split(",") for line in query("nvidia-smi", "--query-compute-apps=pid,used_gpu_memory",
                                            "--format=csv,noheader,nounits").splitlines()]
    try:
        worker = memory_fields(proc / str(pid) / "status")
    except FileNotFoundError:
        worker = {}
    group = {}
    for line in query("ps", "-eo", "pid=,ppid=,rss=").splitlines():
        child, parent, rss_kib = map(int, line.split())
        group[child] = (parent, rss_kib * 1024)
    family = {pid} if pid else set()
    while len(expanded := family | {p for p, (parent, _) in group.items() if parent in family}) > len(family):
        family = expanded
    return {
        "elapsed_s": monotonic() - start,
        "pid": pid,
        "process_rss_bytes": worker.get("VmRSS", 0),
        "process_rss_high_water_bytes": worker.get("VmHWM", 0),
        "family_rss_bytes": sum(group.get(p, (0, 0))[1] for p in family),
        "host_available_bytes": mem["MemAvailable"],
        "swap_used_bytes": mem["SwapTotal"] - mem["SwapFree"],
        "swap_in_pages": int(vm["pswpin"]), "swap_out_pages": int(vm["pswpout"]),
        "disk_free_bytes": shutil.disk_usage(root).free,
        "gpu_free_bytes": gpu_free,
        "gpu_process_bytes": sum(int(mib) * 2**20 for p, mib in apps if int(p) == pid),
        "other_gpu_compute_processes": [{"pid": int(p), "gpu_mib": int(mib)} for p, mib in apps if int(p) != pid],
    }


def disk_bytes(root):
    return int(query("du", "-s", "-B1", str(root)).split()[0])


def measure(root, label, command, *, observe_system_paging=False):
    prefix = root / "measurements" / label
    prefix.parent.mkdir(exist_ok=True, parents=True)
    start = monotonic()
    before = resources(root, 0, start)
    baseline_disk = disk_bytes(root)
    failure = next((f"{key}={before[key]}" for key, value in RESERVES.items() if before[key] < value), None)
    if failure:
        put_json(prefix.with_suffix(".json"), {"before": before, "failure": failure, "command": command})
        raise SystemExit(failure)
    with prefix.with_suffix(".console.log").open("x") as console, prefix.with_suffix(".resources.jsonl").open("x") as stream:
        process = subprocess.Popen(command, stdout=console, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        peak_fields = {
            "peak_process_rss_bytes": "process_rss_high_water_bytes",
            "peak_family_rss_bytes": "family_rss_bytes",
            "peak_gpu_process_sampled_bytes": "gpu_process_bytes",
        }
        peaks = {key: before[field] for key, field in peak_fields.items()}
        minimum = {key: before[key] for key in RESERVES}

        def add_sample(row):
            stream.write(json.dumps(row) + "\n")
            stream.flush()
            for key, field in peak_fields.items():
                peaks[key] = max(peaks[key], row[field])
            for key in minimum:
                minimum[key] = min(minimum[key], row[key])

        stream.write(json.dumps(before) + "\n")
        swap_last = before
        swap_active = 0
        try:
            while process.poll() is None:
                row = resources(root, process.pid, start)
                add_sample(row)
                failure = next((f"{key}={row[key]}" for key, value in RESERVES.items()
                                if row[key] < value), None)
                if row["elapsed_s"] - swap_last["elapsed_s"] >= 5:
                    page_keys = ("swap_in_pages", "swap_out_pages")
                    paging = any(row[key] > swap_last[key] for key in page_keys)
                    swap_active = swap_active + 1 if paging else 0
                    swap_last = row
                    if swap_active >= 3 and not observe_system_paging:
                        failure = "Paging in three successive five-second intervals"
                if failure:
                    break
                sleep(0.5)
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            after = resources(root, 0, start)
            add_sample(after)
            put_json(prefix.with_suffix(".json"), {
                "command": command, "cwd": str(Path.cwd()), "pid": process.pid,
                "exit_code": process.returncode, "failure": failure, "elapsed_s": monotonic() - start,
                "reserves": RESERVES,
                **peaks, "minimum": minimum, "observe_system_paging": observe_system_paging,
                "disk_delta_bytes": disk_bytes(root) - baseline_disk,
                "swap_in_pages": after["swap_in_pages"] - before["swap_in_pages"],
                "swap_out_pages": after["swap_out_pages"] - before["swap_out_pages"],
            })
    if failure:
        raise SystemExit(failure)
    if process.returncode:
        raise SystemExit(process.returncode if process.returncode > 0 else 128 - process.returncode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observe-system-paging", action="store_true")
    parser.add_argument("root", type=Path)
    parser.add_argument("label")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    if not root.is_relative_to(ROOT / "runs") or not args.label.replace("-", "").isalnum():
        parser.error("Expected a project run directory and one phase label")
    measure(root, args.label, args.command, observe_system_paging=args.observe_system_paging)


if __name__ == "__main__":
    main()
