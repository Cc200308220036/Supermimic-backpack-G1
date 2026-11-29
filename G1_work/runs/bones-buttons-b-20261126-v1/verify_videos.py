"""将同步写入的轨迹、首末画面和原始物理记录按控制步对齐。"""

import argparse
from collections import Counter
from functools import lru_cache
import gzip
import json
from pathlib import Path
import subprocess

import numpy as np

from data_tools.fs2_motions import records
from evaluation.tracking_metrics import reference_poses
from training.p4_config import put_json, ROOT

RUN = Path(__file__).resolve().parent
SHORT = RUN / "videos/short-env-0.mp4"


@lru_cache(maxsize=8)
def reference(path):
    return reference_poses({"path": ROOT / path})


def exact(first, second, atol=0):
    np.testing.assert_allclose(first, second, rtol=0, atol=atol)


def inspect_video(path, samples, clips, source):
    meta = json.loads(path.with_suffix(".json").read_text())
    rows = list(records(path.parent / meta["trajectory"]))
    assert meta["source"] == source and path == Path(meta["video"])
    assert meta["seed"] == 42 and Path(meta["actor"]).is_file()
    assert rows[0]["event"] == "initial" and rows[0]["step"] == 0
    assert rows[-1]["step"] == len(samples) == meta["steps"]
    assert [row["step"] for row in rows if "raw_action" in row] == list(range(1, len(samples) + 1))
    maxima = dict(pose_m_or_rad=0., action=0., reference_pose=0.)
    rendered = []
    for row in rows:
        reset = row["event"] in ("initial", "reset")
        clip = clips[row["clip_id"]]
        i = row["step"]
        if reset and i < len(samples):
            sample = samples[i]
            pose, frame = sample["before"], sample["reference_before"]
        elif reset:
            sample = samples[-1]
            pose, frame = sample["after_reset"], sample["after_reset_ref"]
        else:
            sample = samples[i - 1]
            pose = sample["after"]
            assert row["termination_terms"] == sample["flags"]
            frame = min(sample["reference_before"] + 1, clip["end"] - 1)
            assert row["reference_before"] == sample["reference_before"] - clip["start"]
            assert (row["event"] == "terminal") == any(sample["flags"].values())
            exact(row["raw_action"], sample["action"])
        assert frame - clip["start"] == row["reference_local_frame"]
        target = reference(clip["path"])[row["reference_local_frame"]]
        exact(row["qpos"], pose, 3.e-6)
        maxima["pose_m_or_rad"] = max(maxima["pose_m_or_rad"], float(np.max(np.abs(np.asarray(row["qpos"]) - pose))))
        exact(row["reference_qpos"], target)
        if "video_frame" in row:
            assert row["video_frame"] == len(rendered)
            rendered.append({k: row[k] for k in meta["frames"][0]})
    assert rendered == meta["frames"] and rows[-1]["video_frame"] == len(rendered) - 1
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
                            "-show_entries", "stream=codec_name,avg_frame_rate,width,height,nb_read_frames,duration",
                            "-of", "json", str(path)], capture_output=True, text=True, check=True)
    stream, = json.loads(probe.stdout)["streams"]
    assert meta["ffprobe"] == stream and int(stream["nb_read_frames"]) == len(rendered)
    # Decode both image panels at the endpoints and exclude the text strip.
    pixels = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vf",
                             f"select='eq(n,0)+eq(n,{len(rendered)-1})',scale=224:84",
                             "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-threads", "1", "-"],
                            capture_output=True, check=True)
    images = np.frombuffer(pixels.stdout, dtype=np.uint8).reshape(2, 84, 224, 3)
    contrast = [[round(float(half[8:].std()), 3) for half in np.split(image, 2, axis=1)] for image in images]
    assert np.min(contrast) > 1
    return {"video": str(path), "metadata": str(path.with_suffix(".json")), "source": source,
            "actor": meta["actor"], "seed": meta["seed"], "process_id": meta["pid"],
            "steps": len(samples), "frame_count": len(rendered), "ffprobe": stream,
            "head": rendered[0], "tail": rendered[-1], "episodes": meta["episodes"],
            "events": Counter(r["event"] for r in rows), "max_difference": maxima,
            "endpoint_panel_pixel_std": contrast}


def short_video():
    import torch

    clips = {r["clip_id"]: r for r in records(RUN / "data/B/motions.jsonl")}
    samples = []
    for file in sorted((RUN / "B-check/physical-batches").glob("*.pt")):
        for r in torch.load(file, weights_only=True, map_location="cpu")["samples"]:
            e, = (r["env"] == 0).nonzero().flatten().tolist()
            assert r["iteration"] == len(samples)
            samples.append({"before": r["before"]["state"][e, :36].numpy(), "after": r["physical_successor"]["qpos"][e].numpy(),
                            "reference_before": r["before"]["motion_time"][e].item(),
                            "after_reset_ref": r["after_motion_time"][e].item(),
                            "after_reset": r["after_observation"][e, :36].numpy(),
                            "action": r["before"]["action"][e].numpy(),
                            "flags": {k: v[e].item() for k, v in r["termination_terms"].items()}})
    assert len(samples) == 128
    # The simulator stores world coordinates in qpos but recentered coordinates in observations.
    live = next(r for r in samples if not any(r["flags"].values()))
    origin = live["after"][:3] - live["after_reset"][:3]
    for r in samples:
        r["after"][:3] -= origin
    result = inspect_video(SHORT, samples, clips, "training_collection")
    result["world_origin"] = origin.tolist()
    return result


def eval_video(video, report):
    result = json.loads(report.read_text())
    summary, = result["episodes"]
    with gzip.open(report.parent / summary["trace"], "rt") as f:
        episode = json.load(f)
    samples = [{"before": r["before_qpos"], "after": r["after_qpos"], "action": r["raw_action"],
                "reference_before": r["reference_before"], "flags": r["termination_terms"]}
               for r in episode["rollout"]]
    meta = inspect_video(Path(video), samples, {summary["clip_id"]: episode["clip"]}, result["suite"])
    assert Path(meta["actor"]).parent == Path(result["checkpoint"])
    assert meta["process_id"] == json.loads((report.parent / "reload.json").read_text())["process_id"]
    meta["report"] = str(report)
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["short", "final"])
    phase = parser.parse_args().phase
    inventory = [short_video()]
    if phase == "final":
        for group in ["video-iter-004096", "video-iter-008191", "video-independent-buttons"]:
            videos = json.loads((RUN / "eval" / group / "report.json").read_text())["videos"]
            assert len(videos) == 4
            inventory.extend(eval_video(r["video"], Path(r["report"])) for r in videos)
        report, = (RUN / "eval/video-a022").glob("*/report.json")
        path, = (RUN / "videos/a022").glob("*.mp4")
        inventory.append(eval_video(path, report))
    output = RUN / ("short-video-verification.json" if phase == "short" else "video-index.json")
    put_json(output, {"videos": inventory})
    print(f"{len(inventory)} 段视频已与实际物理记录逐步核对，结果见 {output}")


if __name__ == "__main__":
    main()
