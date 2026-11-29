"""Write synchronized physical and reference frames during closed-loop execution."""

from bisect import bisect_right
import json
import os
from pathlib import Path
import subprocess

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from evaluation.tracking_metrics import reference_poses
from training.p4_config import ROOT, put_json


class LiveVideo:
    def __init__(self, model, path, checkpoint, seed, source):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            raise FileExistsError(self.path)
        self.log = self.path.with_suffix(".steps.jsonl").open("x")
        self.summary = dict(video=str(self.path), trajectory=self.log.name, source=source,
                            actor=str(Path(checkpoint) / "actor.pt"), seed=seed, pid=os.getpid(),
                            control_step_s=0.02, fps=25, steps=0, frames=[], episodes=[],
                            camera=dict(azimuth_deg=135, elevation_deg=-11, distance_m=2.9,
                                        target="each panel follows its own pelvis XY at z=0.65 m"))
        self.model = model
        self.data = mujoco.MjData(model)
        self.width, self.height = 560, 416
        self.renderer = mujoco.Renderer(model, height=self.height, width=self.width)
        self.camera = mujoco.MjvCamera()
        self.camera.azimuth, self.camera.elevation, self.camera.distance = 135, -11, 2.9
        self.writer = imageio_ffmpeg.write_frames(str(self.path), (self.width * 2, self.height),
                                                  fps=25, codec="libx264", output_params=["-threads", "2"])
        self.writer.send(None)
        self.clip = self.ref = None
        self.episode_step = 0

    def _event(self, physical, local_frame, kind, *, draw=True, **details):
        target = self.ref[local_frame]
        record = dict(step=self.summary["steps"], episode_step=self.episode_step,
                      time_s=self.summary["steps"] * 0.02, event=kind, clip_id=self.clip["clip_id"],
                      reference_local_frame=local_frame, qpos=physical.tolist(),
                      reference_qpos=target.tolist(), **details)
        if draw:
            image = Image.new("RGB", (2 * self.width, self.height))
            for i, pose in enumerate((physical, target)):
                self.camera.lookat[:] = (*pose[:2], 0.65)
                self.data.qpos[:] = pose
                mujoco.mj_forward(self.model, self.data)
                self.renderer.update_scene(self.data, self.camera)
                image.paste(Image.fromarray(self.renderer.render()), (i * self.width, 0))
            labels = ImageDraw.Draw(image)
            labels.rectangle((0, 0, 2 * self.width, 26), fill="#151a21")
            xy_error = np.linalg.norm(physical[:2] - target[:2])
            labels.text((10, 7), f"Physical    {record['time_s']:.2f} s    {kind}    XY error {xy_error:.2f} m", fill="white")
            clip_name = Path(self.clip["clip_id"]).stem
            labels.text((self.width + 10, 7), f"Reference    {clip_name}    {local_frame}", fill="white")
            self.writer.send(np.asarray(image))
            record["video_frame"] = len(self.summary["frames"])
            self.summary["frames"].append({k: record[k] for k in
                                          ("video_frame", "step", "time_s", "event", "clip_id", "reference_local_frame")})
        self.log.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")

    def start(self, clip, physical, reference_frame):
        self.clip = clip
        self.ref = reference_poses(dict(clip, path=ROOT / clip["path"]))
        self.episode_step = 0
        self.summary["episodes"].append(dict(clip_id=clip["clip_id"], actor_uid=clip.get("actor_uid"),
                                             split=clip.get("split", "train"), start_frame=reference_frame,
                                             start_step=self.summary["steps"], steps=0, termination_terms={}))
        self._event(np.asarray(physical), reference_frame, "reset" if self.summary["steps"] else "initial")

    def step(self, physical, before_frame, action, flags, *, last=False):
        self.episode_step += 1
        self.summary["steps"] += 1
        done = any(flags.values())
        episode = self.summary["episodes"][-1]
        episode.update(steps=self.episode_step, termination_terms=flags,
                       stop_reason=[name for name, active in flags.items() if active]
                       or (["control_limit"] if last else []))
        local_frame = min(before_frame + 1, len(self.ref) - 1)
        kind = "terminal" if done else ("limit" if last else "step")
        self._event(np.asarray(physical), local_frame, kind, draw=done or last or self.episode_step % 2 == 0,
                    raw_action=action, termination_terms=flags, reference_before=before_frame)

    def close(self, *, failed=None):
        try:
            self.writer.close()
            self.renderer.close()
            self.log.close()
            if failed:
                raise RuntimeError(str(failed))
            probe = subprocess.run([
                "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
                "-show_entries", "stream=codec_name,avg_frame_rate,width,height,nb_read_frames,duration",
                "-of", "json", str(self.path),
            ], check=True, capture_output=True, text=True)
            stream, = json.loads(probe.stdout)["streams"]
            self.summary["ffprobe"] = stream
            frames = self.summary["frames"]
            assert frames[0]["step"] == 0 and frames[-1]["step"] == self.summary["steps"]
            assert stream["codec_name"] == "h264" and int(stream["nb_read_frames"]) == len(frames)
            assert (stream["width"], stream["height"]) == (2 * self.width, self.height)
            assert abs(float(stream["duration"]) - len(frames) / 25) < 0.001
        except Exception as exc:
            self.summary["error"] = repr(exc)
            raise
        finally:
            put_json(self.path.with_suffix(".json"), self.summary)


class TrainingVideo:
    """Sample the same environment used by the training replay writer."""

    def __init__(self, runner, output_path, checkpoint, seed, clips, env_id=0):
        self.runner, self.clips, self.env_id = runner, clips, env_id
        self.ends = [c["end"] for c in clips]
        self.env = runner.env.unwrapped
        self.origin = self.env.scene.env_origins[env_id].cpu().numpy()
        self.video = LiveVideo(self.env.sim.mj_model, output_path, checkpoint, seed, "training_collection")
        self.video.summary.update(environment=env_id, weights="online training actor, initialized from actor")

    def _start(self, frame, pose):
        clip = self.clips[bisect_right(self.ends, frame)]
        self.video.start(clip, pose, frame - clip["start"])

    def before_step(self):
        if self.video.clip is None:
            frame = int(self.runner.motion_cmd.time_steps[self.env_id].item())
            pose = self.env.sim.data.qpos[self.env_id].cpu().numpy().copy()
            pose[:3] -= self.origin
            self._start(frame, pose)

    def transition(self, sample):
        slot, = (sample["env"] == self.env_id).nonzero().flatten().tolist()
        before_frame = int(sample["before"]["motion_time"][slot].item())
        flags = {k: bool(v[slot].item()) for k, v in sample["termination_terms"].items()}
        pose = sample["physical_successor"]["qpos"][slot].numpy().copy()
        pose[:3] -= self.origin
        last = self.runner.iteration + 1 == self.runner.cfg.max_iterations
        clip = self.video.clip
        assert clip["start"] <= before_frame < clip["end"]
        self.video.step(pose, before_frame - clip["start"], sample["before"]["action"][slot].tolist(), flags,
                        last=last)
        if any(flags.values()):
            self._start(int(sample["after_motion_time"][slot].item()), sample["after_observation"][slot, :36].numpy())

    def close(self):
        self.video.close()
