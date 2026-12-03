"""Track registered references in independent Warp worlds with shared startup conditions."""

from collections import defaultdict

import mujoco
from mujoco_warp import SetConstGroup
import numpy as np
import torch
import warp as wp

from training.check_backpack import BAG, BAG_GEOM
from training.p4_runner import PhysicalRecorder


def contact_rows(env):
    data = env.sim.wp_data
    n = int(wp.to_torch(data.nacon)[0].item())
    assert n <= data.contact.geom.shape[0]
    world = wp.to_torch(data.contact.worldid)[:n].cpu().numpy()
    geom = wp.to_torch(data.contact.geom)[:n].cpu().numpy()
    dist = wp.to_torch(data.contact.dist)[:n].cpu().numpy()
    model = env.sim.mj_model
    names = tuple(model.geom(i).name for i in range(model.ngeom))
    rows = defaultdict(list)
    for index, (a, b), d in zip(world, geom, dist, strict=True):
        rows[int(index)].append({"geoms": [names[a], names[b]], "dist_m": float(d)})
    return rows


class BatchRecorder(PhysicalRecorder):
    def record_pre_reset(self, env_ids):
        self.terminal = self.read(env_ids)
        self.terminal_contacts = contact_rows(self._env)


def startup_conditions(env):
    return {
        "geom_friction": env.sim.model.geom_friction[0].clone(),
        "body_ipos": env.sim.model.body_ipos[0].clone(),
        "encoder_bias": env.scene["robot"].data.encoder_bias[0].clone(),
    }


def paper_startup_conditions(env):
    """Use nominal mass properties and the foot friction specified in Appendix F.1."""
    foot = env.cfg.events["foot_friction"].params["asset_cfg"]
    robot = env.scene[foot.name]
    local_ids, _ = robot.find_geoms(foot.geom_names)
    friction = env.sim.get_default_field("geom_friction").clone()
    friction[robot.indexing.geom_ids[local_ids], 0] = 1.0
    return {
        "geom_friction": friction,
        "body_ipos": env.sim.get_default_field("body_ipos"),
        "encoder_bias": torch.zeros_like(robot.data.encoder_bias[0]),
    }


def set_startup_conditions(env, conditions):
    for field in ("geom_friction", "body_ipos"):
        value = getattr(env.sim.model, field)
        value.copy_(conditions[field].expand_as(value))
    bias = env.scene["robot"].data.encoder_bias
    bias.copy_(conditions["encoder_bias"].expand_as(bias))
    env.sim.recompute_constants(SetConstGroup.KIN0 | SetConstGroup.INERT0)
    env.scene.env_origins.zero_()


@torch.inference_mode()
def rollouts(runner, clips):
    env = runner.env.unwrapped
    assert env.num_envs == len(clips)
    assert env.physics_dt == 0.005 and env.step_dt == 0.02 and env.cfg.auto_reset
    model = env.sim.mj_model
    assert not model.opt.disableflags & (mujoco.mjtDisableBit.mjDSBL_GRAVITY
                                         | mujoco.mjtDisableBit.mjDSBL_CONTACT
                                         | mujoco.mjtDisableBit.mjDSBL_CONSTRAINT)
    assert np.array_equal(model.opt.gravity, [0.0, 0.0, -9.81])
    assert np.isclose(model.body(BAG).mass.item(), 4.1)
    assert not env.cfg.observations["actor"].enable_corruption
    recorder = env.recorder_manager.get_term("p4_terminal")
    command = runner.motion_cmd
    runner.policy_learner.actor.eval()
    if runner.cfg.actor_obs == "proprio":
        runner._representation._proprio_noise_bounds.zero_()

    starts = torch.tensor([c["start"] for c in clips], device=runner.device)
    ends = torch.tensor([c["end"] for c in clips], device=runner.device)
    limits = torch.tensor([c["ordinary_limit_control_steps"] for c in clips], device=runner.device)
    ids = torch.arange(len(clips), device=runner.device)
    assert torch.equal(ends, runner.motion.motion_ends)
    runner.env.reset()
    command.set_time_steps(ids, starts)
    command._write_reference_state_to_sim(
        ids, command.body_pos_w[:, 0], command.body_quat_w[:, 0],
        command.body_lin_vel_w[:, 0], command.body_ang_vel_w[:, 0],
        command.joint_pos, command.joint_vel,
    )
    env.scene.write_data_to_sim()
    env.sim.forward()
    command.update_relative_body_poses()
    env.sim.sense()
    env.observation_manager.compute(update_history=True, env_ids=ids)
    runner._seed_sim_history()

    context = runner._sim_context.read(env)
    torch.testing.assert_close(context, context[:1].expand_as(context), rtol=0, atol=0)
    physical_context = (context * runner._sim_context.scale + runner._sim_context.mean)[0].tolist()
    terms = env.termination_manager.active_terms
    assert len(terms) <= 8
    flags_weights = (2 ** torch.arange(len(terms), device=runner.device)).view(-1, 1)
    # Only the ordinary time-limit term uses this initial offset. Each row reaches
    # the inherited limit after the registered number of control steps.
    env.episode_length_buf.copy_(env.max_episode_length - limits)
    obs = runner.env.get_observations()
    initial_qpos = recorder.read(ids)["qpos"]
    torch.testing.assert_close(obs["full_state"][:, :36], initial_qpos, rtol=0, atol=3e-6)
    initial_qpos = initial_qpos.cpu().tolist()
    joint = env.action_manager.get_term("joint_pos")
    records = [[] for _ in clips]
    active = np.ones(len(clips), dtype=bool)
    for step in range(int(limits.max().item())):
        pre = command.time_steps.clone()
        state = obs["full_state"]
        represent = runner._representation
        actor_input = runner._build_sim_obs_td(
            represent.represent(state), represent.extract_aux_state(state), obs["actor"], pre, context
        )
        action = runner.policy_learner.actor(actor_input)
        recorder.terminal = None
        obs, reward, done, _ = runner.env.step(action)
        manager = env.termination_manager
        flags = torch.stack(tuple(manager.get_term(name) for name in terms))
        mask = (flags * flags_weights).sum(0)
        assert torch.equal(mask != 0, done.bool())
        current = recorder.read(ids)
        if recorder.terminal is not None:
            for key, value in recorder.terminal.items():
                current[key][done.bool()] = value
        data = torch.cat((pre[:, None], command.time_steps[:, None], mask[:, None],
                          reward[:, None], action, *current.values()), dim=1).cpu().numpy()
        live = np.flatnonzero(active)
        assert np.isfinite(data[live]).all()
        contacts = contact_rows(env)
        for i in live:
            ref, after_ref, flag, real_reward = data[i, :4]
            clip = clips[i]
            assert ref == clip["start"] + step
            termination = {name: bool(int(flag) & (1 << k)) for k, name in enumerate(terms)}
            assert termination["motion_end"] == (ref == clip["end"] - 1)
            assert termination["time_out"] == (step + 1 >= clip["ordinary_limit_control_steps"])
            raw_action, qpos, qvel, target, torque = np.split(data[i, 4:], [29, 65, 100, 129])
            if flag:
                active[i] = False
                pairs = recorder.terminal_contacts[i]
            else:
                assert after_ref == ref + 1
                pairs = contacts[i]
            records[i].append({
                "step": step + 1, "reference_before": int(ref),
                "reference_after_env_step": int(after_ref), "raw_action": raw_action.tolist(),
                "after_qpos": qpos.tolist(), "after_qvel": qvel.tolist(),
                "before_qpos": initial_qpos[i] if step == 0 else records[i][-1]["after_qpos"],
                "joint_pos_target": target.tolist(), "joint_torque": torque.tolist(),
                "termination_terms": termination, "reward_real": float(real_reward), "contacts": pairs,
                "foot_contacts": [p for p in pairs if any("foot" in g or "ankle_roll" in g for g in p["geoms"])],
                "backpack_contacts": [p for p in pairs if BAG_GEOM in p["geoms"]],
            })
        if step == 0:
            torch.testing.assert_close(current["target"], action * joint.scale + joint.offset
                                       - env.scene["robot"].data.encoder_bias)
        if not active.any():
            break
        runner._advance_sim_history(obs["actor"], done)
    assert not active.any()
    return records, physical_context
