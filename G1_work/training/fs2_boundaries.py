"""Verify every loaded reference array and exercise physical clip boundaries."""

import os
from time import perf_counter

import numpy as np
import torch

from data_tools.bones_seed import put_json
from data_tools.fs2_motions import CACHE_RELEASE_BYTES, release_pages
from data_tools.fs1_screen import WIDTHS
from evaluation.backpack_rollout import physical_episode
from supermimic.envs.world_model_env import sample_start
from supermimic.representations import GOAL_FRAME_STRIDE, NUM_GOAL_FRAMES, goal_window_indices
from supermimic.runners.supermimic_runner import SuperMimicRunner
from supermimic.scripts.train_utils import create_env
from training.backpack_task import TASK_ID
from training.check_backpack import BAG_GEOM
from training.check_checkpoint import restore_weights
from training.p4_config import make_env_cfg
from training.p4_runner import PhysicalRecorder, check_sample, count_legal_windows


def verify_device_arrays(motion, pack, output):
    start = perf_counter()
    verified = {}
    chunk = 262144
    for name in WIDTHS:
        with (pack / f"{name}.npy").open("rb") as stream:
            os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    for name, width in WIDTHS.items():
        array = getattr(motion, name)
        assert array.device.type == "cuda" and array.dtype == torch.float32
        with (pack / f"{name}.npy").open("rb", buffering=0) as stream:
            assert np.lib.format.read_magic(stream) == (1, 0)
            shape, is_fortran, dtype = np.lib.format.read_array_header_1_0(stream)
            assert not is_fortran and dtype == np.float32
            assert tuple(array.shape) == shape == (motion.time_step_total, width)
            os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_SEQUENTIAL)
            released = 0
            for first in range(0, shape[0], chunk):
                stop = min(first + chunk, shape[0])
                expected = np.fromfile(stream, dtype=dtype, count=(stop - first) * width)
                np.testing.assert_array_equal(array[first:stop].cpu().numpy(), expected.reshape(-1, width),
                                              err_msg=f"{name} device array differs at {first}")
                if stream.tell() - released >= CACHE_RELEASE_BYTES:
                    released = release_pages(stream, released)
            assert not stream.read(1)
            os.posix_fadvise(stream.fileno(), released, 0, os.POSIX_FADV_DONTNEED)
        verified[name] = {"shape": list(shape), "dtype": str(array.dtype)}
    ends = motion.motion_ends
    np.testing.assert_array_equal(ends.cpu().numpy(), np.load(pack / "motion_ends.npy"))
    starts = torch.cat((ends.new_zeros(1), ends[:-1]))
    references = torch.stack((starts, ends - 1), dim=1).reshape(-1)
    offsets = torch.arange(NUM_GOAL_FRAMES, device=ends.device) * GOAL_FRAME_STRIDE
    expected = torch.minimum(references[:, None] + offsets, (ends - 1).repeat_interleave(2)[:, None])
    torch.testing.assert_close(goal_window_indices(motion, references), expected, rtol=0, atol=0)
    put_json(output / "device-arrays.json", {
        "fps": motion.fps, "clips": len(ends), "frames": motion.time_step_total,
        "arrays": verified, "end_dtype": str(ends.dtype), "last_end": ends[-1].item(),
        "checked_goal_windows": len(references), "elapsed_s": perf_counter() - start,
    })


@torch.inference_mode()
def place(runner, frame):
    env = runner.env.unwrapped
    runner.env.reset()
    ids = torch.zeros(1, dtype=torch.long, device=runner.device)
    runner.motion_cmd.reset_to_frame(ids, frame)
    env.scene.write_data_to_sim(env_ids=ids)
    env.sim.forward()
    runner.motion_cmd.update_relative_body_poses()
    env.sim.sense()
    env.observation_manager.compute(update_history=True, env_ids=ids)
    runner._seed_sim_history()


def verify_physical_replay(runner):
    buf = runner.replay_buffer
    assert buf.num_transitions == 0
    e0, e1, e2 = runner.motion.motion_ends.tolist()
    horizon = runner.cfg.wm.horizon
    first = e0 - horizon
    place(runner, first)
    for frame in range(first, e0):
        assert runner.motion_cmd.time_steps.item() == frame
        assert runner.step() == 1
    cut = buf._storage[0, horizon - 1]
    assert (cut["terminated"] | cut["truncated"]).item()
    reset_frame = runner.motion_cmd.time_steps.item()
    assert reset_frame in (1, e0 + 1, e1 + 1)
    assert not runner.env.unwrapped.action_manager.action.count_nonzero()
    assert runner.step() == 1
    inserted = buf._storage[0, horizon]
    assert inserted["motion_time"].item() == reset_frame
    assert not inserted["prev_action"].count_nonzero()
    assert count_legal_windows(buf, horizon) == 1
    batch = buf.sample(horizon, 64)
    check_sample(batch, runner.motion.motion_ends)
    expected = torch.arange(first, e0, device=runner.device)
    torch.testing.assert_close(batch["motion_time"], expected.expand(64, -1))
    starts = sample_start(buf, runner.cfg.history_length, 256)
    reset = starts["motion_time"] == reset_frame
    assert reset.any()
    assert starts["pad_mask"][reset, :-1].all()
    assert not starts["pad_mask"][reset, -1].any()
    reset_history = starts["sensor_window"][reset]
    torch.testing.assert_close(reset_history, inserted["actor_obs"].expand_as(reset_history))
    return {
        "reference_frames": buf._storage["motion_time"][0, :horizon + 1].tolist(),
        "terminal_flags_before_reset": {"terminated": cut["terminated"].item(),
                                        "truncated": cut["truncated"].item()},
        "exclusive_ends": [e0, e1, e2],
        "legal_windows": 1, "windows_sampled": 64, "actor_starts_sampled": 256,
        "post_reset_actor_starts": reset.sum().item(), "history_reset_padding_verified": True,
    }


def verify_boundaries(cfg, runner_cfg, checkpoint, directory, output):
    from data_tools.fs2_motions import load_prepared

    directed_cfg, inputs = load_prepared(directory)
    env_cfg = make_env_cfg(cfg, inputs["clips"], recorder=PhysicalRecorder,
                           episode_length_s=directed_cfg["episode_length_s"])
    env_cfg.commands["motion"].motion_file = inputs["packed_motion"]
    env = create_env(env_cfg, 1, cfg["device"])
    try:
        runner = SuperMimicRunner(env, runner_cfg, TASK_ID, registry_name=None, device=cfg["device"])
        runner.policy_learner.actor.eval()
        runner._representation._proprio_noise_bounds.zero_()
        restore_weights(runner, checkpoint, config=cfg)
        ends = [row["end"] for row in inputs["clips"]]
        assert runner.motion.motion_ends.tolist() == ends
        model = env.unwrapped.sim.mj_model
        backpack = model.geom(BAG_GEOM)
        bag_mass = float(model.body_mass[model.geom_bodyid[backpack.id]])
        assert np.isclose(bag_mass, 4.1)
        tests = {
            "first_frame": physical_episode(runner, 1, frame=0),
            "first_clip_last_frame": physical_episode(runner, 2, frame=ends[0] - 2),
            "adjacent_clip_first_frame": physical_episode(runner, 1, frame=ends[0]),
            "two_frame_clip": physical_episode(runner, 2, frame=ends[1]),
            "timeout_before_reference_end": physical_episode(runner, 1, frame=0, timeout_next=True),
            "last_frame_and_timeout": physical_episode(runner, 1, frame=ends[-1] - 1, timeout_next=True),
        }
        assert tests["first_frame"]["records"][0]["reference_after_env_step"] == 1
        assert [r["reference_before"] for r in tests["first_clip_last_frame"]["records"]] == [ends[0] - 2, ends[0] - 1]
        assert tests["first_clip_last_frame"]["reached_clip_end_without_failure"]
        assert tests["adjacent_clip_first_frame"]["records"][0]["clip_index"] == 1
        assert tests["adjacent_clip_first_frame"]["records"][0]["reference_after_env_step"] == ends[0] + 1
        assert [r["reference_before"] for r in tests["two_frame_clip"]["records"]] == [ends[1], ends[1] + 1]
        assert tests["two_frame_clip"]["reached_clip_end_without_failure"]
        assert tests["timeout_before_reference_end"]["time_out"] and not tests["timeout_before_reference_end"]["motion_end"]
        assert tests["last_frame_and_timeout"]["time_out"] and tests["last_frame_and_timeout"]["motion_end"]
        start_after_reset = set()
        # The contact sensor's history is created during physical sampling.
        with torch.inference_mode():
            for _ in range(24):
                runner.env.reset()
                frame = runner.motion_cmd.time_steps.item()
                assert frame in (1, ends[0] + 1, ends[1] + 1)
                start_after_reset.add(frame)
        assert start_after_reset == {1, ends[0] + 1, ends[1] + 1}
        replay = verify_physical_replay(runner)
        put_json(output / "boundaries.json", {
            "motion_names": runner.motion.motion_names, "exclusive_ends": ends,
            "backpack_kg": bag_mass, "reset_observed_frames": sorted(start_after_reset),
            "cases": tests, "physical_replay": replay,
        })
    finally:
        env.close()
