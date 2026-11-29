"""在工程根目录使用指定解释器运行。每个物理任务分别记录命令、退出状态和资源。"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

from training.fs2_capacity import read_checkpoint_metadata
from training.p4_config import ROOT, put_json

RUN = Path(__file__).resolve().parent
INIT = ROOT / "runs/bones-full-20261126-fs3-frame-v1/formal/checkpoints/iter-043455"
PYTHON = ROOT / ".venv/Supermimic/bin/python"
CACHE = RUN / "cache"
MID, FINAL = [RUN / "B/checkpoints" / f"iter-{i:06}" for i in (4096, 8191)]
SHORT_VIDEO = RUN / "videos/short-env-0.mp4"


def read(path):
    return json.loads(path.read_text())


def run_module(module, *args, label=None):
    command = [str(PYTHON), "-B", "-u", "-m", module, *map(str, args)]
    if label:
        command = [str(PYTHON), "-B", "-m", "training.fs2_measure", "--observe-system-paging",
                   str(RUN), label, *command]
    print(shlex.join(command), flush=True)
    subprocess.run(command, check=True)


def verify(job, iterations):
    output = RUN / job
    run_module("training.fs3_collection", output, RUN / "button-training-B.json")
    report = read(output / "exposure-report.json")
    stats = read(output / "summary.json")
    assert report["physical_transitions"] == iterations * 512 == stats["env_transitions"]
    assert report["agrees_with_online_counts"]
    assert report["pools"]["button"]["physical_transitions"] == 64 * iterations
    assert report["pools"]["general"]["physical_transitions"] == 448 * iterations
    replay = read(output / "replay-sampling.json")
    assert all(replay[k]["button_samples"] > 0 and replay[k]["general_samples"] > 0
               for k in ("world_model", "actor"))
    initial = read_checkpoint_metadata(output / "checkpoints/iter-000000")
    assert Path(initial["initial_checkpoint"]).resolve() == INIT
    assert set(initial["optimizer_steps"].values()) == {0}
    last = read_checkpoint_metadata(output / "checkpoints" / f"iter-{iterations - 1:06}")
    assert last["optimizer_steps"] == stats["optimizer_steps"]
    minima = {key: float("inf") for key in ("wm", "actor", "critic")}
    updates = 0
    with (output / "training.jsonl").open() as stream:
        for i, line in enumerate(stream):
            row = json.loads(line)
            assert row["iteration"] == i and row["env_transitions"] == 512
            for update in row["learning"]:
                updates += 1
                for key in minima:
                    delta = update[key]["max_parameter_delta"]
                    assert delta > 0 and update[key]["grad_l2"] > 0
                    minima[key] = min(minima[key], delta)
    assert i + 1 == iterations and updates == stats["updates"]
    assert all(value > 0 for value in last["optimizer_steps"].values())
    if job == "B-check":
        assert SHORT_VIDEO.stat().st_size and SHORT_VIDEO.with_suffix(".json").is_file()
        subprocess.run([str(PYTHON), "-B", str(RUN / "verify_videos.py"), "short"], check=True)
    put_json(output / "verified.json", {"iterations": iterations, "updates": updates,
             "optimizer_steps": last["optimizer_steps"], "minimum_update_parameter_delta": minima,
             "initial_fixed_outputs": initial["initial_fixed_outputs"], "replay": replay,
             "schedule": report["schedule_verification"], "pools": report["pools"]})


def train(job):
    args = ["run", RUN / job, "--dataset", RUN / "data" / job, "--initialize-from", INIT,
            "--cache", CACHE]
    if job == "B-check":
        args.extend(["--live-video-path", SHORT_VIDEO])
    run_module("training.fs2_capacity", *args, label="train-" + job)


def evaluate(label, suite, seed, models, options=()):
    run_module("evaluation.fs3_evaluate", RUN / "eval" / label, suite, seed, "--cache", CACHE,
               *options, *models, label=label)


def snapshot_video(checkpoint):
    read_checkpoint_metadata(checkpoint)
    evaluate("video-" + checkpoint.name, "button-video", 42, [checkpoint],
             ["--episodes", RUN / "video-training-episodes.json",
              "--live-video-dir", RUN / "videos" / checkpoint.name])


def formal():
    assert (RUN / "B-check/verified.json").is_file()
    with ThreadPoolExecutor(2) as pool:
        training = pool.submit(train, "B")
        while not (MID / "files.json").is_file():
            if training.done():
                training.result()
                if not (MID / "files.json").is_file():
                    raise RuntimeError("训练结束时缺少第 4096 轮快照")
                break
            time.sleep(1)
        video = pool.submit(snapshot_video, MID)
        training.result()
        snapshot_video(FINAL)
        video.result()
    verify("B", 8192)


def evaluate_suites(jobs):
    with ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(evaluate, *job) for job in jobs]
        for future in futures:
            future.result()


def tuning():
    jobs = [(f"{suite}-{seed}", suite, seed, [INIT, MID, FINAL],
             ["--button-index", RUN / "tuning-buttons.jsonl"] if suite == "tuning-buttons" else [])
            for suite in ("tuning-buttons", "tuning", "old", "a022") for seed in (42, 43)]
    evaluate_suites(jobs)
    from results_b import select
    select()


def independent():
    pick = Path(read(RUN / "selection.json")["selected"])
    jobs = [
        ("video-independent-buttons", "button-video", 42, [pick],
         ["--episodes", RUN / "video-independent-episodes.json",
          "--live-video-dir", RUN / "videos/independent-buttons"]),
        ("video-a022", "a022", 42, [pick], ["--live-video-dir", RUN / "videos/a022"]),
        ("exact-a022-43", "a022", 43, [pick], []),
    ]
    for seed in (42, 43):
        jobs.extend([(f"test-buttons-{seed}", "test-buttons", seed, [INIT, pick], []),
                     (f"test-{seed}", "test", seed, [INIT, pick], []),
                     (f"exact-old-{seed}", "old", seed, [pick], ["--serial"])])
    evaluate_suites(jobs)
    run_module("training.fs2_capacity", "reload", RUN / "reload-B",
               "--initialize-from", pick, "--cache", CACHE, label="reload-B")
    from results_b import finish, walk_comparisons
    with ThreadPoolExecutor(2) as pool:
        walks = pool.submit(walk_comparisons)
        finish()
        walks.result()
    subprocess.run([str(PYTHON), "-B", str(RUN / "verify_videos.py"), "final"], check=True)
    subprocess.run([str(PYTHON), "-B", str(RUN / "build_report.py")], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["check", "formal", "tuning", "independent", "all"])
    phase = parser.parse_args().phase
    assert Path(sys.executable) == PYTHON and Path.cwd() == ROOT
    assert os.environ["PYTHONPATH"] == str(ROOT)
    assert os.environ["OPENBLAS_NUM_THREADS"] == os.environ["OMP_NUM_THREADS"] == "1"
    if phase in ("check", "all"):
        train("B-check")
        verify("B-check", 128)
    if phase in ("formal", "all"):
        formal()
    if phase in ("tuning", "all"):
        tuning()
    if phase in ("independent", "all"):
        independent()
