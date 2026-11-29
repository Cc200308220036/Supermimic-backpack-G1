"""Record physical sampling in bounded batches and verify clip exposure."""

import argparse
from collections import Counter, defaultdict, deque
import csv
import json
from pathlib import Path

import numpy as np
import torch

from training.p4_config import put_json

FRAME_KEY = "pre_step_reference_by_iteration_and_env"
THIRDS = ("early", "middle", "late")


class PhysicalBatches:
    def __init__(self, output, batch_iterations, terms):
        self.directory = output / "physical-batches"
        self.directory.mkdir()
        self.batch_iterations = batch_iterations
        self.terms = tuple(terms)
        assert len(self.terms) <= 8
        self.frames, self.flags, self.samples = [], [], []
        put_json(self.directory / "format.json", {
            "batch_iterations": batch_iterations, "pre_step_frame_dtype": "int64",
            "termination_bits_low_to_high": self.terms,
            "detailed_samples": "first two environments plus all terminated environments",
        })

    def append(self, before, flags, sample):
        assert tuple(flags) == self.terms
        masks = torch.stack(tuple(flags.values())).cpu().numpy()
        masks = np.packbits(masks, axis=0, bitorder="little").squeeze(0)
        self.frames.append(before.cpu().numpy())
        self.flags.append(masks)
        self.samples.append(sample)
        if len(self.frames) == self.batch_iterations:
            self.flush()
            return True
        return False

    def flush(self):
        if not self.frames:
            return
        start = self.samples[0]["iteration"]
        stem = f"iterations-{start:06d}"
        detail = self.directory / (stem + ".pt")
        frames = self.directory / (stem + ".npz")
        tmp = detail.with_suffix(".tmp")
        torch.save({"samples": self.samples}, tmp)
        tmp.rename(detail)
        tmp = frames.with_suffix(".tmp")
        with tmp.open("wb") as stream:
            np.savez_compressed(stream, first_iteration=start,
                                **{FRAME_KEY: np.stack(self.frames)},
                                termination_masks=np.stack(self.flags))
        tmp.rename(frames)
        self.frames.clear()
        self.flags.clear()
        self.samples.clear()


class ClipSchedule:
    """Assign scheduled clip starts during the existing command resampling."""

    def __init__(self, runner, output, settings):
        self.runner = runner
        self.output = output
        self.minimum = settings["minimum_iterations"]
        self.supplement_after = settings["supplement_after_iterations"]
        self.supplement_reference_steps = settings["supplement_reference_steps"]
        runner.iteration = -1
        self.command = command = runner.motion_cmd
        assert command.cfg.sampling_mode == "start"
        assert all(bounds == (0.0, 0.0)
                   for spec in (command.cfg.pose_range, command.cfg.velocity_range)
                   for bounds in spec.values())
        assert command.cfg.joint_position_range == (0.0, 0.0)
        count = len(runner.clip_counts)
        self.starts = torch.cat((runner.motion.motion_ends.new_zeros(1), runner.motion.motion_ends[:-1]))
        order = np.random.default_rng(settings["seed"]).permutation(count)
        self.pending = deque(order.tolist())
        self.normal_resample = command._resample_command
        self.assignments = []
        self.assigned = self.passes = 0
        self.complete = False
        self.missing = count
        command._resample_command = self.resample
        put_json(output / "schedule-plan.json", {
            "ordering": "seeded permutation of ordered training clips",
            "seed": settings["seed"], "ordered_clip_indices": order.tolist(),
            "target": count, "minimum_iterations": self.minimum,
            "maximum_iterations": runner.cfg.max_iterations,
            "initialization": "reference first frame at the environment's normal reset",
            "supplement_after_iterations": self.supplement_after,
            "supplement_reference_steps": self.supplement_reference_steps,
            "fallback": "after each batch with an exhausted queue, enqueue any still-unseen clip",
        })

    def resample(self, env_ids):
        self.normal_resample(env_ids)
        size = min(len(env_ids), len(self.pending))
        if size == 0:
            return
        env_ids = env_ids[:size]
        indices = [self.pending.popleft() for _ in range(size)]
        frames = self.starts[indices]
        if self.runner.iteration + 1 >= self.supplement_after:
            frames = torch.maximum(
                frames, self.runner.motion.motion_ends[indices] - self.supplement_reference_steps
            )
        cmd = self.command
        cmd.set_time_steps(env_ids, frames)
        cmd._write_reference_state_to_sim(
            env_ids, cmd.body_pos_w[env_ids, 0], cmd.body_quat_w[env_ids, 0],
            cmd.body_lin_vel_w[env_ids, 0], cmd.body_ang_vel_w[env_ids, 0],
            cmd.joint_pos[env_ids], cmd.joint_vel[env_ids],
        )
        self.assigned += size
        self.assignments.append({
            "after_iteration": getattr(self.runner, "iteration", -1),
            "environment_indices": env_ids.tolist(), "clip_indices": indices,
            "reset_reference_frames": frames.tolist(),
            "pass": self.passes,
        })

    def save_progress(self, *, update_queue=True):
        with (self.output / "schedule-assignments.jsonl").open("a") as stream:
            for row in self.assignments:
                stream.write(json.dumps(row) + "\n")
        self.assignments.clear()
        missing = (self.runner.clip_counts == 0).nonzero().flatten().tolist()
        self.missing = len(missing)
        if update_queue and not self.pending and missing:
            self.passes += 1
            self.pending.extend(missing)
            with (self.output / "schedule-supplements.jsonl").open("a") as stream:
                stream.write(json.dumps({"after_iteration": self.runner.iteration,
                                         "clip_indices": missing, "pass": self.passes}) + "\n")
        self.complete = not missing
        with (self.output / "schedule-progress.jsonl").open("a") as stream:
            stream.write(json.dumps({
                "iteration": getattr(self.runner, "iteration", -1), "assigned": self.assigned,
                "covered": len(self.starts) - self.missing, "zero_exposure": self.missing,
                "pending": len(self.pending), "supplemental_passes": self.passes,
            }) + "\n")

    def should_finish(self):
        return self.complete and self.runner.iteration + 1 >= self.minimum


def schedule_assignments(output, starts, ends):
    path = output / "schedule-assignments.jsonl"
    if not path.exists():
        return {}, None
    plan = json.loads((output / "schedule-plan.json").read_text())
    frame_offset = plan.get("pre_action_frame_offset", 1)
    scheduled = {}
    total = suffix = retry = 0
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            after = row["after_iteration"]
            group = scheduled.setdefault(after + 1, {})
            retries = row.get("retry_by_environment", [row["pass"]] * len(row["environment_indices"]))
            for env, clip, frame, ordinal in zip(row["environment_indices"], row["clip_indices"],
                                                 row["reset_reference_frames"], retries, strict=True):
                assert starts[clip] <= frame < ends[clip] - frame_offset
                assert env not in group
                group[env] = (clip, frame + frame_offset)
                total += 1
                suffix += int(frame != starts[clip])
                retry += int(ordinal > 0)
    return scheduled, {"assignments": total, "suffix_assignments": suffix, "retry_assignments": retry}


def recompute_exposure(output, clips, button_train, *, check_summary=True):
    ends = np.array([clip["end"] for clip in clips], dtype=np.int64)
    starts = np.r_[0, ends[:-1]]
    frames = ends - starts
    batches = output / "physical-batches"
    terms = json.loads((batches / "format.json").read_text())["termination_bits_low_to_high"]
    exposure = np.zeros(len(clips), dtype=np.int64)
    seen = np.zeros(ends[-1], dtype=bool)
    thirds = np.zeros((3, len(clips)), dtype=np.int64)
    flags = np.zeros((len(terms), len(clips)), dtype=np.int64)
    next_iteration = total = confirmed = 0
    scheduled, schedule = schedule_assignments(output, starts, ends)
    plan_path = output / "schedule-plan.json"
    plan = json.loads(plan_path.read_text()) if plan_path.exists() else {}
    slots = plan.get("button_slots", 0)
    button_mask = np.zeros(len(clips), dtype=bool)
    pending_suffix = defaultdict(deque)
    continuation_examples = {"button": [], "general": []}
    first_frames = Counter()
    resumed_frames = Counter()
    if slots:
        button_mask[plan["button_clip_indices"]] = True
        assert {clip["clip_id"] for i, clip in enumerate(clips) if button_mask[i]} == {
            row["stable_id"] for row in button_train
        }
    checkpoints = {int(p.name.split("-")[1]): p.name for p in (output / "checkpoints").glob("iter-*")}
    saved_exposure = {}
    for path in sorted(batches.glob("iterations-*.npz")):
        with np.load(path, allow_pickle=False) as data:
            ref = data[FRAME_KEY]
            masks = data["termination_masks"]
            assert data["first_iteration"].item() == next_iteration and ref.shape == masks.shape
            assert ref.dtype == np.int64 and ref.min() >= 0 and ref.max() < ends[-1]
            for offset in range(len(ref)):
                assignments = scheduled.pop(next_iteration + offset, {})
                for env, (clip, frame) in assignments.items():
                    observed = ref[offset, env]
                    assert observed == frame and starts[clip] <= observed < ends[clip]
                    if slots:
                        pool = "button" if env < slots else "general"
                        assert bool(button_mask[clip]) == (env < slots)
                        if observed == starts[clip]:
                            first_frames[pool] += 1
                        else:
                            assert pending_suffix[frame], (pool, env, clip, frame)
                            previous_it, previous_env, mask = pending_suffix[frame].popleft()
                            resumed_frames[pool] += 1
                            if len(continuation_examples[pool]) < 3:
                                continuation_examples[pool].append({
                                    "clip_id": clips[clip]["clip_id"],
                                    "terminal_iteration": previous_it, "terminal_env": previous_env,
                                    "terminal_flags": [term for j, term in enumerate(terms) if mask & (1 << j)],
                                    "last_sampled_local_frame": frame - 1 - int(starts[clip]),
                                    "resumed_iteration": next_iteration + offset, "resumed_env": env,
                                    "resumed_local_frame": frame - int(starts[clip]),
                                })
                    confirmed += 1
                if slots:
                    env_ids = np.flatnonzero(masks[offset])
                    terminal = ref[offset, env_ids]
                    terminal_ends = ends[np.searchsorted(ends, terminal, side="right")]
                    for env, frame, end in zip(env_ids, terminal, terminal_ends, strict=True):
                        if frame + 1 < end:
                            pending_suffix[int(frame) + 1].append(
                                (next_iteration + offset, int(env), int(masks[offset, env]))
                            )
            next_iteration += len(ref)
            total += ref.size
        frame_stream = ref.ravel()
        index = np.searchsorted(ends, frame_stream, side="right")
        if slots:
            observed_buttons = button_mask[index].reshape(ref.shape)
            assert observed_buttons[:, :slots].all() and not observed_buttons[:, slots:].any()
        first_iteration = next_iteration - len(ref)
        frame_offset = 0
        for iteration in range(first_iteration, next_iteration):
            if iteration in checkpoints:
                prefix_samples = (iteration - first_iteration + 1) * ref.shape[1]
                seen[frame_stream[frame_offset:prefix_samples]] = True
                frame_offset = prefix_samples
                observed = np.bincount(index[:prefix_samples], minlength=len(clips))
                covered = np.count_nonzero((exposure > 0) | (observed > 0))
                saved_exposure[checkpoints[iteration]] = {
                    "covered": int(covered), "clips": len(clips),
                    "physical_transitions": (iteration + 1) * ref.shape[1],
                    "unique_reference_frames": int(np.count_nonzero(seen)),
                }
        seen[frame_stream[frame_offset:]] = True
        exposure += np.bincount(index, minlength=len(clips))
        local = ref.ravel() - starts[index]
        third = 3 * local // frames[index]
        for t in range(3):
            thirds[t] += np.bincount(index[third == t], minlength=len(clips))
        for j in range(len(terms)):
            flags[j] += np.bincount(index[(masks.ravel() & (1 << j)) != 0], minlength=len(clips))
    assert np.array_equal(thirds.sum(axis=0), exposure) and exposure.sum() == total
    assert total > 0
    if schedule is not None:
        assert all(iteration >= next_iteration for iteration in scheduled)
        schedule["confirmed_next_pre_action_frame"] = confirmed
        schedule["assignments_after_last_transition"] = sum(map(len, scheduled.values()))
        assert confirmed + schedule["assignments_after_last_transition"] == schedule["assignments"]
    if check_summary:
        summary = json.loads((output / "summary.json").read_text())
        assert total == summary["env_transitions"]
        assert dict(zip(terms, flags.sum(axis=1).tolist(), strict=True)) == summary["termination_terms"]
        assert exposure.tolist() == [summary["clip_transitions"][clip["clip_id"]] for clip in clips]
    if saved_exposure:
        put_json(output / "exposure-at-checkpoints.json", saved_exposure)
    distinct = np.add.reduceat(seen, starts, dtype=np.int64)
    total_distinct = int(distinct.sum())
    pools = {}
    if slots:
        for pool, selected in (("button", button_mask), ("general", ~button_mask)):
            pools[pool] = {
                "clips": int(selected.sum()), "reference_frames": int(frames[selected].sum()),
                "covered_clips": int(np.count_nonzero(exposure[selected])),
                "physical_transitions": int(exposure[selected].sum()),
                "unique_reference_frames": int(distinct[selected].sum()),
                "confirmed_reference_starts": first_frames[pool],
                "confirmed_resumed_starts": resumed_frames[pool],
                "pending_suffix_starts_at_end": sum(len(events) for frame, events in pending_suffix.items()
                                                    if selected[np.searchsorted(ends, frame, side="right")]),
                "continuation_examples": continuation_examples[pool],
            }
    progress = output / "schedule-progress.jsonl"
    if check_summary and progress.exists():
        last = json.loads(progress.read_text().splitlines()[-1])
        if "covered_frames" in last:
            assert last["covered_frames"] == total_distinct
    columns = ["clip_id", "category", "frames", "physical_transitions", "zero_exposure",
               "unique_reference_frames", "unsampled_reference_frames",
               *THIRDS, *terms]
    with (output / "exposure.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        buttons = {}
        by_button = {row["stable_id"]: row for row in button_train}
        for i, clip in enumerate(clips):
            row = dict(zip(columns, (
                clip["clip_id"], clip["category"], clip["frames"], int(exposure[i]),
                bool(exposure[i] == 0), int(distinct[i]), int(frames[i] - distinct[i]),
                *thirds[:, i].tolist(), *flags[:, i].tolist(),
            ), strict=True))
            writer.writerow(row)
            if clip["clip_id"] in by_button:
                buttons[clip["clip_id"]] = row | {"action_family": by_button[clip["clip_id"]]["action_family"]}
    put_json(output / "exposure-report.json", {
        "iterations": next_iteration, "physical_transitions": total, "clips": len(clips),
        "covered": int(np.count_nonzero(exposure)), "zero_exposure": int((exposure == 0).sum()),
        "reference_frames": int(ends[-1]), "unique_reference_frames": total_distinct,
        "unsampled_reference_frames": int(ends[-1]) - total_distinct,
        "all_frames_observed_in_clips": int(np.count_nonzero(distinct == frames)),
        "thirds": dict(zip(THIRDS, thirds.sum(axis=1).tolist(), strict=True)),
        "coverage_by_third": dict(zip(THIRDS, np.count_nonzero(thirds, axis=1).tolist(), strict=True)),
        "terminations": dict(zip(terms, flags.sum(axis=1).tolist(), strict=True)),
        "training_buttons": list(buttons.values()), "agrees_with_online_counts": check_summary,
        "schedule_verification": schedule,
        **({"pools": pools} if pools else {}),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("release_verification", type=Path)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    clips = json.loads((args.output / "configuration.json").read_text())["inputs"]["clips"]
    button_train = json.loads(args.release_verification.read_text())["button_train"]
    recompute_exposure(args.output, clips, button_train, check_summary=not args.partial)
