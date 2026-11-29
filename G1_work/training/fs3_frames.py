"""Cover each current reference frame through real physics in one training run."""

from collections import deque
from itertools import cycle
import json

import numpy as np
import torch

from training.p4_config import put_json


class FrameSchedule:
    """Start each clip at frame zero and resume unvisited suffixes after a reset."""

    def __init__(self, runner, output, settings):
        self.runner = runner
        self.output = output
        self.command = command = runner.motion_cmd
        assert command.cfg.sampling_mode == "start"
        assert command.cfg.joint_position_range == (0.0, 0.0)
        assert all(bounds == (0.0, 0.0)
                   for spec in (command.cfg.pose_range, command.cfg.velocity_range)
                   for bounds in spec.values())

        self.ends = runner.motion.motion_ends.cpu().numpy()
        starts = np.r_[0, self.ends[:-1]]
        lengths = self.ends - starts
        rng = np.random.default_rng(settings["seed"])
        order = rng.permutation(len(starts))
        # Distribute the longest clips before the final, sparsely occupied rounds.
        order = order[np.argsort(-(lengths[order] // 1024), kind="stable")]
        self.starts = starts
        self.button_slots = settings.get("button_slots", 0)
        button_ids = set(settings.get("button_clip_ids", ()))
        self.button_mask = np.array([name in button_ids for name in runner.motion.motion_names])
        if (bool(button_ids) != bool(self.button_slots)
                or self.button_mask.sum() != len(button_ids)
                or not 0 <= self.button_slots < runner.env.num_envs):
            raise ValueError("Invalid button clip identifiers or number of environments")
        general_order = order[~self.button_mask[order]]
        button_order = order[self.button_mask[order]]
        self.queues = [deque((int(i), int(starts[i]), 0) for i in pool)
                       for pool in (general_order, button_order)]
        if not len(general_order) or len(button_order) < self.button_slots:
            raise ValueError("The assigned environments need distinct initial references")
        self.rotations = [cycle(pool.tolist()) for pool in (general_order, button_order)]
        self.active = {}
        self.seen = np.zeros(self.ends[-1], dtype=bool)
        self.missing = len(self.seen)
        self.assignments = []
        self.assigned = self.resumed = self.requeued = 0
        self.minimum = settings["minimum_iterations"]
        self.ids = torch.arange(runner.env.num_envs, device=runner.device)
        self.hold = torch.zeros_like(self.ids, dtype=torch.bool)
        self.has_hold = False

        runner.iteration = -1
        self.normal_reset = command.reset
        self.normal_update = command._update_command
        command.reset = self.reset
        command._update_command = self.update

        put_json(output / "schedule-plan.json", {
            "ordering": "seeded permutation within descending 1024-frame length bands",
            "seed": settings["seed"], "ordered_clip_indices": order.tolist(),
            "button_slots": self.button_slots, "button_clip_indices": button_order.tolist(),
            "target_clips": len(starts), "target_frames": len(self.seen),
            "minimum_iterations": self.minimum, "maximum_iterations": runner.cfg.max_iterations,
            "pre_action_frame_offset": 0,
            "resume": "after a physical terminal transition, queue the next frame of its unfinished clip",
        })

    def reset(self, env_ids):
        ids = env_ids.tolist()
        previous = self.command.time_steps[env_ids].tolist() if self.active else ()
        for env, frame in zip(ids, previous):
            request = self.active.pop(env, None)
            if request is None:
                continue
            clip, start, retry = request
            end = int(self.ends[clip])
            assert start <= frame < end
            if frame + 1 < end:
                queue = self.queues[int(env < self.button_slots)]
                # In the button pool every initial reference gets a turn before retries.
                if self.button_slots and env >= self.button_slots:
                    queue.appendleft((clip, frame + 1, retry + 1))
                else:
                    queue.append((clip, frame + 1, retry + 1))
                self.requeued += 1

        result = self.normal_reset(env_ids)
        size = len(ids) if self.button_slots else min(len(ids), len(self.queues[0]))
        if not size:
            return result
        ids, env_ids = ids[:size], env_ids[:size]
        requests = []
        for env in ids:
            pool = int(env < self.button_slots)
            if self.queues[pool]:
                requests.append(self.queues[pool].popleft())
            else:
                clip = next(self.rotations[pool])
                requests.append((clip, int(self.starts[clip]), 0))
        indices, frames, retries = zip(*requests, strict=True)
        self.active.update(zip(ids, requests, strict=True))
        cmd = self.command
        cmd.set_time_steps(env_ids, torch.as_tensor(frames, device=self.runner.device))
        cmd._write_reference_state_to_sim(
            env_ids, cmd.body_pos_w[env_ids, 0], cmd.body_quat_w[env_ids, 0],
            cmd.body_lin_vel_w[env_ids, 0], cmd.body_ang_vel_w[env_ids, 0],
            cmd.joint_pos[env_ids], cmd.joint_vel[env_ids],
        )
        # The first observation after this reset must use exactly the placed frame.
        self.hold[env_ids] = True
        self.has_hold = True
        self.assigned += size
        self.resumed += sum(bool(retry) for retry in retries)
        self.assignments.append({
            "after_iteration": self.runner.iteration,
            "environment_indices": ids, "clip_indices": indices,
            "reset_reference_frames": frames, "pass": max(retries),
            "retry_by_environment": retries,
        })
        return result

    def update(self, env_ids=None):
        if not self.has_hold:
            return self.normal_update(env_ids)
        ids = self.ids if env_ids is None else env_ids
        movable = ids[~self.hold[ids]]
        self.hold[ids] = False
        self.has_hold = False
        if movable.numel():
            return self.normal_update(movable)
        self.command.update_relative_body_poses()

    def observe(self, pre_action):
        self.seen[pre_action.numpy()] = True

    def save_progress(self, *, update_queue=True):
        with (self.output / "schedule-assignments.jsonl").open("a") as stream:
            for row in self.assignments:
                stream.write(json.dumps(row) + "\n")
        self.assignments.clear()
        self.missing = len(self.seen) - int(np.count_nonzero(self.seen))
        with (self.output / "schedule-progress.jsonl").open("a") as stream:
            stream.write(json.dumps({
                "iteration": self.runner.iteration, "assigned": self.assigned,
                "resumed": self.resumed, "requeued": self.requeued,
                "covered_frames": len(self.seen) - self.missing, "missing_frames": self.missing,
                "active": len(self.active), "pending": sum(map(len, self.queues)),
            }) + "\n")
        if update_queue and not any(self.queues) and not self.active:
            assert self.missing == 0, f"Scheduled work exhausted with {self.missing} frames missing"

    def should_finish(self):
        return self.missing == 0 and self.runner.iteration + 1 >= self.minimum
