"""Run a reloaded backpack Actor in the physical training scene."""

import mujoco
import torch

from supermimic.representations import goal_window_indices

from evaluation.tracking_metrics import pelvis_pitch
from training.check_backpack import BAG_GEOM, contacts


def contact_pairs(env, pairs):
    model = env.sim.mj_model
    return [
        {"geoms": [model.geom(first).name, model.geom(second).name], "dist_m": distance}
        for first, second, distance in pairs
    ]


@torch.inference_mode()
def physical_episode(runner, steps, *, frame, timeout_next=False, capture_actor=None, live_video=None, clip_info=None):
    """Auto-reset stays enabled; the recorder reads the final physical state first."""
    env = runner.env.unwrapped
    command = runner.motion_cmd
    physics = env.sim.mj_model
    recorder = env.recorder_manager.get_term("p4_terminal")
    recorder.include_contacts = True
    assert env.num_envs == 1
    assert not physics.opt.disableflags & (mujoco.mjtDisableBit.mjDSBL_GRAVITY
                                          | mujoco.mjtDisableBit.mjDSBL_CONTACT
                                          | mujoco.mjtDisableBit.mjDSBL_CONSTRAINT)
    assert list(physics.opt.gravity) == [0.0, 0.0, -9.81]
    # Reset manager state, then place the robot at the chosen reference frame.
    runner.env.reset()
    ids = torch.zeros(1, dtype=torch.long, device=runner.device)
    command.reset_to_frame(ids, frame)
    env.scene.write_data_to_sim()
    env.sim.forward()
    command.update_relative_body_poses()
    env.sim.sense()
    # The manager caches observations from env.reset(), before reset_to_frame().
    # Backfill after the explicit placement so inference starts from this clip.
    env.observation_manager.compute(update_history=True, env_ids=ids)
    assert command.time_steps.item() == frame
    context = runner._sim_context.read(env)
    runner._seed_sim_history()
    torch.testing.assert_close(runner._sim_history, runner._sim_history[:, :1].expand_as(runner._sim_history))
    if timeout_next:
        env.episode_length_buf.fill_(env.max_episode_length - 1)
    records = []
    joint = env.action_manager.get_term("joint_pos")
    model = command.motion
    for _ in range(steps):
        obs = runner.env.get_observations()
        state = obs["full_state"]
        ref = command.time_steps.clone()
        clip = torch.searchsorted(model.motion_ends, ref, right=True).item()
        clip_end = model.motion_ends[clip].item()
        # Targets are relative to the *current* physical base and pre-step reference.
        actor_input = runner._build_sim_obs_td(
            runner._representation.represent(state),
            runner._representation.extract_aux_state(state),
            obs["actor"], ref, context,
        )
        action = runner.policy_learner.actor(actor_input)
        if capture_actor is not None:
            capture_actor(len(records), actor_input, action)
        raw_previous = env.action_manager.action.clone()
        before = recorder.read(slice(None))
        if not records:
            torch.testing.assert_close(state[:, :36], before["qpos"], atol=3e-6, rtol=0)
            torch.testing.assert_close(actor_input["history"][:, -1], obs["actor"], atol=3e-6, rtol=0)
            if live_video is not None:
                live_video.start(clip_info, before["qpos"][0].tolist(), frame - clip_info["start"])
        recorder.terminal = None
        reaches_time_limit = env.episode_length_buf.item() + 1 >= env.max_episode_length
        next_obs, reward, done, _ = runner.env.step(action)
        after_index = command.time_steps.item()
        terms = {k: bool(env.termination_manager.get_term(k).item())
                 for k in env.termination_manager.active_terms}
        finished = bool(done.item())
        assert finished == any(terms.values())
        assert terms["motion_end"] == (ref.item() == clip_end - 1)
        assert terms["time_out"] == reaches_time_limit
        if finished:
            assert recorder.terminal is not None
        else:
            assert after_index == ref.item() + 1
        physical = recorder.terminal if finished else recorder.read(slice(None))
        torch.testing.assert_close(physical["target"],
                                   action * joint.scale + joint.offset - env.scene["robot"].data.encoder_bias)
        assert all(torch.isfinite(v).all() for v in physical.values()) and torch.isfinite(reward).all()
        end_pose = physical["qpos"][0].tolist()
        if live_video is not None:
            live_video.step(end_pose, ref.item() - clip_info["start"], action[0].tolist(), terms,
                            last=len(records) + 1 == steps)
        pairs = contact_pairs(env, recorder.terminal_contacts if finished else contacts(env))
        window = goal_window_indices(model, ref)[0].tolist()
        assert window == [min(ref.item() + 5 * i, clip_end - 1) for i in range(10)]
        records.append({
            "step": len(records) + 1, "time_s": (len(records) + 1) * env.step_dt,
            "clip_index": clip, "reference_before": ref.item(), "reference_after_env_step": after_index,
            "reference_goal_window": window, "ref_root_pos_w": model.root_pos_w[ref].squeeze(0).tolist(),
            "ref_joint_pos": model.joint_pos[ref].squeeze(0).tolist(), "before_full_state": state[0].tolist(),
            "before_proprio": obs["actor"][0].tolist(), "before_qpos": before["qpos"][0].tolist(),
            "raw_action": action[0].tolist(), "previous_action": raw_previous[0].tolist(),
            "joint_pos_target": physical["target"][0].tolist(), "joint_torque": physical["torque"][0].tolist(),
            "after_qpos": end_pose, "after_qvel": physical["qvel"][0].tolist(),
            "pelvis_pitch_rad": pelvis_pitch(end_pose), "pelvis_position_w": end_pose[:3],
            "reward_real": reward.item(), "termination_terms": terms,
            "contacts": pairs, "foot_contacts": [
                pair for pair in pairs if any("ankle_roll" in name or "foot" in name for name in pair["geoms"])
            ], "backpack_contacts": [pair for pair in pairs if BAG_GEOM in pair["geoms"]],
            "after_reset_initial_state": next_obs["full_state"][0].tolist() if finished else None,
        })
        runner._advance_sim_history(next_obs["actor"], done)
        if finished:
            assert torch.count_nonzero(env.action_manager.action) == 0
            torch.testing.assert_close(runner._sim_history, runner._sim_history[:, :1].expand_as(runner._sim_history))
            break
    last = records[-1]
    flags = last["termination_terms"]
    failed = any(value for name, value in flags.items() if name not in {"time_out", "motion_end"})
    assert max(abs(a - b) for a, b in zip(records[0]["before_qpos"], last["after_qpos"], strict=True)) > 0
    return {
        "start_frame": frame, "step_count": len(records), "failure": failed,
        "time_out": flags["time_out"], "motion_end": flags["motion_end"],
        "reached_clip_end_without_failure": flags["motion_end"] and not failed,
        "evaluation_step_limit": not any(flags.values()), "termination_terms": flags,
        "total_reward_real": sum(row["reward_real"] for row in records),
        "normalized_context": context[0].tolist(), "records": records,
    }
