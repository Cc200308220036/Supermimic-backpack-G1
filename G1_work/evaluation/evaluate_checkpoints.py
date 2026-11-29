"""Run a repeatable matrix of physical evaluations in fresh processes."""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

from training.p4_config import ROOT, RUNS, put_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--label", required=True)
    parser.add_argument("--seed", type=int, action="append", default=[])
    parser.add_argument("--scope", default="full")
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--evaluation-set", type=Path)
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--video-clip", action="append", default=[])
    args = parser.parse_args()
    if not all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value)
               for value in (args.label, args.scope)):
        parser.error("Expected a simple label and scope")
    checkpoints = list(dict.fromkeys(p.resolve(strict=True) for p in args.checkpoints))
    if any(not p.is_relative_to(RUNS) or p.parent.name != "checkpoints" for p in checkpoints):
        parser.error("Expected snapshots under runs/<run>/checkpoints")
    seeds = list(dict.fromkeys(args.seed)) or [None]
    if any(seed is not None and not 0 <= seed <= 2**32 - 1 for seed in seeds):
        parser.error("Seeds must be in [0, 2**32 - 1]")

    batch = RUNS / f"evaluation-batch-{args.label}"
    batch.mkdir()
    jobs = []
    for checkpoint in checkpoints:
        for seed in seeds:
            label = f"{args.label}-seed-{seed}" if seed is not None else args.label
            output = checkpoint.parent.parent / f"evaluation-{label}-{checkpoint.name}-{args.scope}"
            command = [sys.executable, "-B", "-m", "evaluation.evaluate_motion", str(checkpoint),
                       "--scope", args.scope, "--label", label]
            if seed is not None:
                command.extend(["--seed", str(seed)])
            for option, path in (("--protocol", args.protocol), ("--evaluation-set", args.evaluation_set)):
                if path is not None:
                    command.extend([option, str(path.resolve(strict=True))])
            if args.video:
                command.append("--video")
            for name in args.video_clip:
                command.extend(["--video-clip", name])
            jobs.append({"checkpoint": str(checkpoint), "seed_override": seed,
                         "output": str(output), "command": command, "status": "pending"})

    index = batch / "batch.json"
    put_json(index, jobs)
    for number, job in enumerate(jobs, start=1):
        job["status"] = "running"
        put_json(index, jobs)
        log = batch / f"job-{number:03d}.log"
        print(f"Running {job['output']}", flush=True)
        with log.open("w") as stream:
            result = subprocess.run(job["command"], cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
        job["returncode"] = result.returncode
        job["log"] = log.name
        if result.returncode == 0:
            output = Path(job["output"])
            report = json.loads((output / "report.json").read_text())
            job.update(status="complete", report=str(output / "report.json"),
                       splits=report["splits"], p5_pass=report["p5_pass"],
                       acceptance_pass=report["acceptance_pass"],
                       meets_nominal_thresholds=report["meets_nominal_thresholds"],
                       rollout_realtime_factor=report["rollout_realtime_factor"])
        else:
            job["status"] = "error"
        put_json(index, jobs)
    if any(job["status"] != "complete" for job in jobs):
        sys.exit(f"Evaluation batch failed. See {index}")


if __name__ == "__main__":
    main()
