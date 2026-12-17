from __future__ import annotations

import json
import math
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from tempfile import mkdtemp
from typing import TYPE_CHECKING, Annotated, Literal

import torch
import tyro
import wandb
from tensordict import TensorDict

from supermimic.envs.velocity_world_model_env import VelocityWorldModelEnv
from supermimic.envs.world_model_env import WorldModelEnv, sample_start
from supermimic.learners.policy_learner import (
  ActorCriticPolicyLearner,
  ActorCriticPolicyLearnerCfg,
  BpttPolicyLearner,
  BpttPolicyLearnerCfg,
)
from supermimic.learners.velocity_values import TaskValues, VelocityActorCritic
from supermimic.learners.wm_learner import WorldModelLearner, WorldModelLearnerCfg
from supermimic.models import Dynamics, MultiEncoderAE, build_mlp
from supermimic.replay_buffer import FieldSpec, ReplayBuffer
from supermimic.representations import StateRepresentation, create_representation
from supermimic.runners.exporter import export_actor_as_onnx, export_velocity_as_onnx
from supermimic.runners.reset_sampling import ReturnSampler, ReturnSamplerCfg
from supermimic.runners.training_history import (
  current_stage,
  parent_history,
  write_history,
)
from supermimic.sim_context import SimContext
from supermimic.tasks.robust_base import ActionDelayQueue, HandForceManager
from supermimic.tasks.task_spec import (
  TasksCfg,
  build_actor_obs_td,
  resolve_task_specs,
)
from supermimic.tasks.velocity import (
  COMMAND_FIELDS,
  COMMAND_STEPS,
  EXTERNAL,
  REFERENCE,
  SPEED_COORDINATES,
  VelocityMotionCommand,
)
from supermimic.utils.helpers import (
  extract_action_scale_offset,
  unpack_obs_dims,
)
from supermimic.utils.logger import Logger
from supermimic.utils.wandb_artifacts import download_model_dir, log_model_artifact

if TYPE_CHECKING:
  from mjlab.rl import RslRlVecEnvWrapper

BpttCfg = Annotated[BpttPolicyLearnerCfg, tyro.conf.subcommand(name="bptt")]
ActorCriticCfg = Annotated[
  ActorCriticPolicyLearnerCfg, tyro.conf.subcommand(name="actor-critic")
]


@dataclass
class SuperMimicRunnerCfg:
  wandb_project: str = "supermimic"
  run_name: str | None = None
  wandb_run_path: str | None = None
  headless: bool = True
  buffer_size: int = 1000
  representation: str = "gencoord"  # "gencoord" or "maxcoord"
  actor_obs: str = "rep_state"  # "rep_state" or "proprio"
  log_interval: int = 10
  save_interval: int = 1000
  retain_actor_rounds: tuple[int, ...] = ()
  """Completed training rounds at which to keep a local actor and its configuration."""
  history_length: int = 1
  termination_softness: float = 0.05
  dynamics_hidden_dims: tuple[int, ...] = (2048, 2048, 2048)
  wm: WorldModelLearnerCfg = field(default_factory=WorldModelLearnerCfg)
  max_iterations: int = 1000000
  replay_ratio: int = 16
  latent_dim: int = 32
  actor_hidden_dims: tuple[int, ...] = (2048, 1024, 512, 256)
  velocity_encoder_hidden_dims: tuple[int, ...] = (256, 256)
  """Hidden layer widths for the 10-frame history-conditioned velocity encoder."""
  critic_hidden_dims: tuple[int, ...] = (256, 128)
  latent_bc_weight: float = 1e-1
  """Weight on the latent BC loss pulling non-anchor encoders toward the
  anchor encoder's latent on the same state. 0 disables."""
  tasks: TasksCfg = field(default_factory=TasksCfg)
  """Per-task hyperparameters."""
  velocity_distillation: bool = False
  """Train the reference-velocity interface and motion tracker jointly."""
  velocity_gait_weight: float = 0.0
  navigation_commands: bool = False
  mixed_navigation: bool = False
  straight_heading_weight: float = 0.0
  expanded_design: str | None = None
  expanded_phase: str = "arms"
  low_speed: float = 0.0
  standing_pose: str | None = None
  palm_weight: float = 0.0
  velocity_encoder_only: bool = False
  train_shared_decoder: bool = False
  """Train the velocity encoder and shared decoder during velocity continuation."""
  wm_only: bool = False
  """Step 1 warm-start: freeze actor/critic and train only the world model under new PD/DR."""
  motion_adam: bool = True
  """Use Adam optimizer for motion warm-start fine-tuning."""
  motion_cosine_lr: bool = True
  """Use cosine LR decay over max_iterations during motion warm-start fine-tuning."""
  balance_steady_sources: bool = False
  arm_weight: float = 0.25
  full_body_weight: float = 0.0
  full_body_phase_recheck: bool = False
  support_pose_weight: float = 0.0
  pelvis_foot_weight: float = 0.0
  """Reward pelvis and foot geometry on the same matched support frame."""
  upper_body_pose_weight: float = 0.0
  """Reward upper-body arm joints, elbow/hand position and hand orientation on the same matched support frame."""
  parent_training_record: str | None = None
  external_motion_manifest: str | None = None
  external_motion_holdout: str | None = None
  velocity_history_encoder: tyro.conf.Suppress[bool] = False
  """Set by ten-frame velocity reward continuation; saved for actor reconstruction."""
  velocity_history_backward_batch_size: int = 512
  """Total motion and velocity trajectories per backward pass with the history encoder."""
  slot_mix: dict[str, float] = field(
    default_factory=lambda: {"motion": 1.0, "velocity": 0.0}
  )
  """Fractional slot allocation per task. Must sum to 1.0."""
  policy: BpttCfg | ActorCriticCfg = field(default_factory=ActorCriticCfg)

  sampling_mode: Literal["uniform", "adaptive", "start", "return"] = "return"
  """RSI reset distribution: 'return' (concentrate resets on the bins where the
  policy earns low return; see ReturnSampler) or one of mjlab's native modes.
  train.py resolves this into the motion command's cfg before the env is built
  ('return' drives mjlab's 'external' mode)."""
  return_sampler: ReturnSamplerCfg = field(default_factory=ReturnSamplerCfg)

  def __post_init__(self) -> None:
    if any(not 1 <= n <= self.max_iterations for n in self.retain_actor_rounds):
      raise ValueError("权重保存轮数应在第 1 轮和最后一轮之间")


@dataclass
class WorldModel:
  """The world model plus the env dimensions that sized it."""

  representation: StateRepresentation
  dynamics: Dynamics
  sim_context: SimContext
  num_goals: int
  num_actions: int

  def bundle(self) -> dict:
    """The ``world_model.pt`` contents."""
    return {
      "dynamics": self.dynamics.state_dict(),
      "sim_context": self.sim_context.state_dict(),
    }

  def load_bundle(self, bundle: dict) -> None:
    """Load a ``world_model.pt`` bundle."""
    self.dynamics.load_state_dict(bundle["dynamics"])
    self.sim_context.load_state_dict(bundle["sim_context"])


def build_world_model(
  cfg: SuperMimicRunnerCfg, env: RslRlVecEnvWrapper, device: str
) -> WorldModel:
  """Construct the representation and dynamics for ``env`` sized by ``cfg``.

  Resets ``env`` to read its observation dimensions.
  """
  if cfg.history_length > 1 and cfg.actor_obs != "proprio":
    raise RuntimeError(
      "history_length > 1 requires actor_obs='proprio' (--runner.actor-obs proprio)"
    )

  obs, _ = env.reset()
  num_full_state, num_goals = unpack_obs_dims(obs)
  num_actions = env.num_actions

  print(f"[INFO] State Dim: {num_full_state}, Goal Dim: {num_goals}")

  sim_context = SimContext.from_env(env.unwrapped)
  sim_ctx_dim = sim_context.output_dim
  print(
    f"[INFO] Sim Context: {sim_ctx_dim} dim ({[s.name for s in sim_context.specs]})"
  )

  default_joint_pos = env.unwrapped.scene["robot"].data.default_joint_pos[0].to(device)
  representation = create_representation(
    cfg.representation,
    num_full_state,
    num_actions,
    env.unwrapped.step_dt,
    env.unwrapped.cfg.decimation,
    default_joint_pos,
    actor_obs_mode=cfg.actor_obs,
  ).to(device)

  representation.bind(env.unwrapped, sim_context)

  print(
    f"[INFO] Representation: {cfg.representation} "
    f"(full={representation.full_state_dim}, rep={representation.rep_state_dim}, "
    f"pred={representation.prediction_dim})"
  )

  action_scale, action_offset = extract_action_scale_offset(env)
  dynamics = Dynamics(
    representation,
    num_actions,
    sim_ctx_dim,
    action_scale,
    action_offset,
    hidden_dims=cfg.dynamics_hidden_dims,
  ).to(device)

  return WorldModel(
    representation=representation,
    dynamics=dynamics,
    sim_context=sim_context,
    num_goals=num_goals,
    num_actions=num_actions,
  )


def build_actor(
  cfg: SuperMimicRunnerCfg, wm: WorldModel, device: str
) -> MultiEncoderAE:
  """Actor sized by ``cfg``; the resolved task specs live on ``actor.task_specs``."""
  representation = wm.representation
  obs_dim = (
    representation.rep_state_dim
    if cfg.actor_obs == "rep_state"
    else representation.proprio_obs_dim(wm.num_actions)
  )
  return MultiEncoderAE(
    obs_dim=obs_dim,
    action_dim=wm.num_actions,
    task_specs=resolve_task_specs(
      cfg.tasks, representation, wm.num_goals, device,
      velocity_distillation=cfg.velocity_distillation or cfg.velocity_history_encoder,
    ),
    slot_mix=cfg.slot_mix,
    latent_dim=cfg.latent_dim,
    hidden_dims=cfg.actor_hidden_dims,
    latent_bc_weight=cfg.latent_bc_weight,
    history_length=cfg.history_length,
    velocity_distillation=cfg.velocity_distillation,
    velocity_history_encoder=cfg.velocity_history_encoder,
    velocity_encoder_hidden_dims=cfg.velocity_encoder_hidden_dims,
  ).to(device)


def load_wandb_checkpoint(wandb_run_path: str, wm: WorldModel, device: str) -> None:
  """Warm-start ``wm`` from another W&B run's world-model bundle."""
  print(f"[INFO] Loading World Model from W&B: {wandb_run_path}")
  run = wandb.Api().run(wandb_run_path)
  wm.load_bundle(
    torch.load(download_model_dir(run) / "world_model.pt", map_location=device)
  )


class Ratio:
  def __init__(self, ratio: float) -> None:
    self._ratio = ratio
    self._prev: int | None = None

  def __call__(self, step: int) -> int:
    step = int(step)
    if self._ratio == 0:
      return 0
    if self._ratio < 0:
      return 1
    if self._prev is None:
      self._prev = step
      return 1
    repeats = int((step - self._prev) * self._ratio)
    self._prev += repeats / self._ratio
    return repeats


class SuperMimicRunner:
  """Trains the world model and the multi-encoder actor.

  Each task owns a contiguous slot of the env batch and its own goal encoder.
  All tasks share the motion-tracking reward.
  """

  cfg: SuperMimicRunnerCfg
  _initialize_from: Path | None = None
  _motion_warmstart: Path | None = None

  def __init__(
    self,
    env: RslRlVecEnvWrapper,
    cfg: SuperMimicRunnerCfg,
    task_id: str,
    registry_name: str | None = None,
    device: str = "cuda:0",
    initialize_from: str | None = None,
    motion_warmstart: str | None = None,
  ):
    self.env = env
    self.cfg = cfg
    self.task_id = task_id
    self.registry_name = registry_name
    self.device = device
    self._robust_cfg: dict = getattr(env.unwrapped.cfg, "_robust_base_cfg", None) or {}
    if cfg.train_shared_decoder and (initialize_from is None or cfg.velocity_encoder_only):
      raise ValueError("联合训练共享解码器需要接续速度训练，并关闭仅训练速度编码器的选项")
    if initialize_from is not None and motion_warmstart is not None:
      raise ValueError("Cannot use --initialize-from and --motion-warmstart together")
    if cfg.velocity_distillation:
      self._validate_distillation(initialize_from)
    if initialize_from is not None:
      self._initialize_from = Path(initialize_from).expanduser().resolve(strict=True)
      self._validate_continuation()
      self._motion_probe = None
      self._verified_first_update = False
      self._source_counts = torch.zeros(2, dtype=torch.long, device=device)
    if motion_warmstart is not None:
      self._motion_warmstart = Path(motion_warmstart).expanduser().resolve(strict=True)
      print(f"[INFO] Motion warm-start from: {self._motion_warmstart} (wm_only={cfg.wm_only})", flush=True)

    self._init_common()
    self._init_policy()
    self.external_matcher = None
    if cfg.external_motion_manifest:
      from supermimic.tasks.external_motion import ExternalMotionMatcher

      self.external_matcher = ExternalMotionMatcher(
        self.motion_cmd, env.unwrapped.sim.mj_model, cfg.external_motion_manifest,
        cfg.external_motion_holdout, cfg.policy.horizon, env.unwrapped.cfg.seed,
        balance_steady_sources=cfg.balance_steady_sources,
      )

    self.logger = Logger(
      run_name=cfg.run_name,
      num_envs=env.num_envs,
      max_episode_length=env.max_episode_length,
      device=device,
    )

  def _validate_continuation(self) -> None:
    cmd = self.env.unwrapped.command_manager.get_term("motion")
    if not isinstance(cmd, VelocityMotionCommand) or self.cfg.wandb_run_path:
      raise ValueError(
        "Velocity continuation requires a local motion index and checkpoint"
      )
    cfg = self.cfg
    layout = (cfg.actor_obs, cfg.history_length)
    if cfg.representation != "gencoord" or layout not in {("rep_state", 1), ("proprio", 10)}:
      raise ValueError("Velocity continuation expects rep_state/1 or proprio/10 on gencoord")
    cfg.velocity_history_encoder = layout == ("proprio", 10)
    self._initial_step = 140000  # Original single-frame initialization predates metadata.
    self._restore_velocity_value = False
    metadata_file = self._initialize_from / "metadata.json"
    if cfg.velocity_history_encoder or metadata_file.is_file():
      metadata = json.loads(metadata_file.read_text())
      if metadata["velocity_coordinates"] != SPEED_COORDINATES:
        raise ValueError("Checkpoint velocity coordinates differ from the training commands")
      if cfg.velocity_history_encoder:
        source = metadata["runner"]
        if (source["actor_obs"], source["history_length"]) != layout or not (
          source["velocity_distillation"] or source.get("velocity_history_encoder")
        ):
          raise ValueError("Expected a ten-frame checkpoint with a history-conditioned velocity encoder")
      distill = metadata.get("training_mode") == "velocity_distillation"
      self._initial_step = metadata["initial_step"] + metadata[
        "training_steps" if distill else "continuation_steps"
      ]
      self._restore_velocity_value = not distill
    if cfg.slot_mix != {"motion": 0.5, "velocity": 0.5}:
      raise ValueError("Velocity continuation requires equal motion and velocity slots")
    if self.env.num_envs % 2 or cfg.policy.batch_size % 2:
      raise ValueError(
        "Velocity continuation requires even environment and policy batch sizes"
      )
    if not isinstance(cfg.policy, ActorCriticPolicyLearnerCfg):
      raise ValueError("Velocity continuation requires an actor-critic learner")
    if not 0 < cfg.policy.horizon <= COMMAND_STEPS:
      raise ValueError("Velocity rollout must fit the current and next command periods")
    if not math.isclose(self.env.unwrapped.step_dt, 0.02):
      raise ValueError("Velocity continuation requires a 20 ms control step")

  def _validate_distillation(self, initialize_from: str | None) -> None:
    cfg = self.cfg
    if initialize_from is not None or cfg.wandb_run_path is not None:
      raise ValueError("Velocity distillation initializes a new run")
    if (cfg.representation, cfg.actor_obs, cfg.history_length) != ("gencoord", "proprio", 10):
      raise ValueError("Velocity distillation uses generalized coordinates and ten proprioceptive frames")
    if cfg.slot_mix != {"motion": 0.5, "velocity": 0.5} or cfg.latent_bc_weight != 0:
      raise ValueError("Velocity distillation uses equal task slots and zero latent alignment weight")
    if not isinstance(cfg.policy, ActorCriticPolicyLearnerCfg):
      raise ValueError("Velocity distillation requires an actor-critic learner")
    if self.env.num_envs % 2 or cfg.policy.batch_size % 2:
      raise ValueError("Velocity distillation requires even environment and policy batch sizes")
    if not math.isclose(self.env.unwrapped.step_dt, 0.02):
      raise ValueError("Velocity distillation requires a 20 ms control step")

  def _load_initial(self, name: str):
    return torch.load(
      self._initialize_from / name, map_location=self.device, weights_only=True
    )

  def _init_common(self) -> None:
    wm = build_world_model(self.cfg, self.env, self.device)
    self._wm = wm
    self._representation = wm.representation
    self._dynamics = wm.dynamics
    self._sim_context = wm.sim_context
    self._num_goals = wm.num_goals
    self._num_actions = wm.num_actions

    if self._initialize_from is not None:
      bundle = self._load_initial("world_model.pt")
      for name in ("action_scale", "action_offset"):
        expected = getattr(wm.dynamics, name, None)
        stored = bundle["dynamics"].get(name)
        if expected is not None and stored is not None:
          torch.testing.assert_close(stored, expected, rtol=0, atol=0)
      wm.load_bundle(bundle)
    elif self._motion_warmstart is not None:
      bundle = torch.load(
        self._motion_warmstart / "world_model.pt",
        map_location=self.device,
        weights_only=True,
      )
      for name in ("action_scale", "action_offset"):
        expected = getattr(wm.dynamics, name, None)
        stored = bundle["dynamics"].get(name)
        if expected is not None and stored is not None:
          torch.testing.assert_close(stored, expected, rtol=0, atol=0)
      wm.load_bundle(bundle)
      print("[INFO] Loaded world_model.pt for motion warm-start (action_scale/offset verified)", flush=True)
    elif self.cfg.wandb_run_path is not None:
      load_wandb_checkpoint(self.cfg.wandb_run_path, wm, self.device)

    self.action_manager = self.env.unwrapped.action_manager
    self.motion_cmd = self.env.unwrapped.command_manager.get_term("motion")
    self.motion = self.motion_cmd.motion

    hf_cfg = self._robust_cfg.get("hand_force", {})
    self._hand_force_mgr: HandForceManager | None = (
      HandForceManager(self.env.unwrapped, hf_cfg, device=self.device)
      if hf_cfg.get("enabled", False)
      else None
    )
    if self._hand_force_mgr is not None:
      print(
        f"[INFO] HandForceManager enabled on {hf_cfg.get('body_name', 'right_wrist_yaw_link')} "
        f"(active_prob={hf_cfg.get('active_prob', 0.35)}, max={hf_cfg.get('sim_ctx_max_force_n', 25.0)}N)",
        flush=True,
      )

    delay_cfg = self._robust_cfg.get("action_delay", {})
    self._action_delay_queue: ActionDelayQueue | None = (
      ActionDelayQueue(
        self.env.num_envs,
        self._num_actions,
        tuple(float(x) for x in delay_cfg["probs"]),
        device=self.device,
      )
      if delay_cfg.get("enabled", False)
      else None
    )
    if self._action_delay_queue is not None:
      print(f"[INFO] ActionDelayQueue enabled (probs={delay_cfg['probs']})", flush=True)

    self._last_policy_action = torch.zeros(
      (self.env.num_envs, self._num_actions), dtype=torch.float32, device=self.device
    )
    self._prev_policy_action = torch.zeros_like(self._last_policy_action)

    self.replay_buffer = ReplayBuffer(
      schema=self._buffer_schema(),
      buffer_size=self.cfg.buffer_size,
      num_envs=self.env.num_envs,
      device=self.device,
    )
    self.world_model_learner = WorldModelLearner(
      self._dynamics,
      self._representation,
      self.cfg.wm,
      device=self.device,
      adam=(
        self._initialize_from is not None
        or self.cfg.velocity_distillation
        or (self._motion_warmstart is not None and self.cfg.motion_adam)
      ),
    )

    self._pending_norm_updates: list[tuple] = []
    self._sim_history: torch.Tensor | None = None

  def _physical_sensor(self, sensor):
    noisy = self._representation.add_proprio_noise(sensor)
    cmd = self.motion_cmd
    if getattr(cmd, "start_arms", None) is not None:
      tick = self.env.unwrapped.common_step_counter
      nav = cmd.navigation
      age = tick - nav.stance_tick
      active = nav.stance_cycle(tick) & (age < cmd.start_arms.hold + cmd.start_arms.ramp)
      speed = slice(cmd.motion_count, None)
      clean = sensor[speed].clone()
      clean[:, 6:6 + self._num_actions] -= cmd.robot.data.encoder_bias[speed]
      noisy[speed] = torch.where(active[:, None], clean, noisy[speed])
    return noisy

  def _seed_sim_history(self) -> None:
    """Seed the real-sim obs-history ring with the noised current sensor."""
    if self.cfg.history_length == 1:
      return
    seed = self._physical_sensor(
      self.env.get_observations()["actor"].to(self.device)
    )
    self._sim_history = seed.unsqueeze(1).repeat(1, self.cfg.history_length, 1)

  def _collection_history(self, sensor: torch.Tensor) -> torch.Tensor:
    """The ``(B, history_length, sensor_dim)`` window for a real-sim actor step.
    history_length > 1 needs ``_seed_sim_history()`` first."""
    if self.cfg.history_length == 1:
      return sensor.unsqueeze(1)
    assert self._sim_history is not None
    return self._sim_history

  def _advance_sim_history(self, next_actor: torch.Tensor, dones: torch.Tensor) -> None:
    """Append the noised next sensor; rows whose episode just reset repeat that
    single realization, matching the warm-start padding."""
    if self.cfg.history_length == 1:
      return
    assert self._sim_history is not None
    next_sensor = self._physical_sensor(next_actor)
    shifted = torch.cat([self._sim_history[:, 1:], next_sensor.unsqueeze(1)], dim=1)
    reset = dones.bool().view(-1, 1, 1)
    self._sim_history = torch.where(reset, next_sensor.unsqueeze(1), shifted)

  @property
  def _stores_actor_obs(self) -> bool:
    """The buffer carries the real sensor only for its sole reader, the
    history warm-start (``sample_start``)."""
    return (
      self._representation.actor_obs_mode == "proprio" and self.cfg.history_length > 1
    )

  def _buffer_schema(self) -> dict[str, FieldSpec]:
    """Replay buffer fields."""
    schema = {
      "state": FieldSpec(self._representation.full_state_dim),
      "action": FieldSpec(self._num_actions),
      "prev_action": FieldSpec(self._num_actions),
      "motion_time": FieldSpec(dtype=torch.long),
      "terminated": FieldSpec(dtype=torch.bool),
      "truncated": FieldSpec(dtype=torch.bool),
    }
    if self._stores_actor_obs:
      schema["actor_obs"] = FieldSpec(
        self._representation.proprio_obs_dim(self._num_actions)
      )
    schema["sim_ctx"] = FieldSpec(self._sim_context.output_dim)
    if self._robust_cfg:
      schema["prev2_action"] = FieldSpec(self._num_actions)
    if self._initialize_from is not None:
      schema.update(COMMAND_FIELDS)
      if self.cfg.standing_pose:
        schema["stance_cycle"] = FieldSpec(dtype=torch.bool)
      if self.cfg.mixed_navigation:
        schema["velocity_period"] = FieldSpec(dtype=torch.long)
      if self.cfg.straight_heading_weight:
        schema["straight_count"] = FieldSpec(dtype=torch.long)
        schema["straight_origin"] = FieldSpec(2)
      if self.cfg.expanded_design:
        schema["natural_start"] = FieldSpec(dtype=torch.bool)
      if getattr(self.motion_cmd, "direction_target", None):
        schema["segment_origin"] = FieldSpec(2)
      schema["next_state"] = FieldSpec(self._representation.full_state_dim)
    return schema

  def _step_and_store(
    self,
    actions: torch.Tensor,
    curr_states: torch.Tensor,
    actor_td: TensorDict,
    extra_fields: dict[str, torch.Tensor],
    *,
    policy_actions: torch.Tensor | None = None,
  ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict[str, object]]:
    """Step the env, write the transition to the replay buffer and queue
    ``actor_td`` for the actor-normalizer update."""
    motion_cmd = self.env.unwrapped.command_manager.get_term("motion")
    motion_times = motion_cmd.time_steps.clone()

    raw_actions = actions.detach().clone()
    pol_actions = raw_actions if policy_actions is None else policy_actions.detach().clone()
    if self._robust_cfg:
      prev_action = self._last_policy_action.clone()
      prev2_action = self._prev_policy_action.clone()
    else:
      prev_action = self.action_manager.action.clone()
      prev2_action = None

    next_obs, rewards, dones, extras = self.env.step(actions)

    truncated = extras.get(
      "time_outs",
      torch.zeros(self.env.num_envs, dtype=torch.bool, device=self.device),
    )
    terminated = dones.bool() & ~truncated

    fields: dict[str, torch.Tensor] = {
      "state": curr_states,
      "action": raw_actions,
      "prev_action": prev_action,
      "motion_time": motion_times,
      "terminated": terminated,
      "truncated": truncated,
      **extra_fields,
    }
    if prev2_action is not None:
      fields["prev2_action"] = prev2_action
    if self._initialize_from is not None:
      fields["next_state"] = torch.where(
        dones.bool()[:, None], motion_cmd.post_state, next_obs["full_state"]
      )
    self.replay_buffer.insert(TensorDict(fields, batch_size=[self.env.num_envs]))

    self._pending_norm_updates.append(
      (curr_states.clone(), raw_actions.clone(), actor_td.detach().clone())
    )
    done_mask = dones.bool()
    self._prev_policy_action = torch.where(
      done_mask[:, None], torch.zeros_like(self._prev_policy_action), self._last_policy_action
    )
    self._last_policy_action = torch.where(
      done_mask[:, None], torch.zeros_like(self._last_policy_action), pol_actions
    )
    return next_obs, rewards, dones, extras

  def _flush_normalization(self) -> None:
    """Apply queued normalizer updates. Call outside ``inference_mode()``."""
    if not self._pending_norm_updates:
      return
    states, actions, actor_inputs = zip(*self._pending_norm_updates, strict=True)
    self.world_model_learner.update_normalization(torch.cat(states), torch.cat(actions))
    if not self.cfg.wm_only:
      self._update_actor_normalization(actor_inputs)
    self._pending_norm_updates.clear()

  def _create_log_dir(self) -> Path:
    """Create and return a timestamped log directory."""
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_dir = Path("logs", self.task_id, timestamp)
    try:
      log_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
      log_dir = Path(mkdtemp(prefix=timestamp + "_", dir=log_dir.parent))
    print(f"[INFO] Logging to {log_dir}")
    return log_dir

  def _init_wandb(self, log_dir: Path) -> None:
    """Initialize the W&B run and link the registry artifacts."""
    wandb_config = {
      "env_cfg": asdict(self.env.cfg),
      "runner_cfg": asdict(self.cfg),
    }

    default_name = f"{self.task_id}-{log_dir.name}"
    wandb.init(
      project=self.cfg.wandb_project,
      name=self.cfg.run_name or default_name,
      config=wandb_config,
    )

    if self.registry_name:
      api = wandb.Api()
      for name in self.registry_name.split(","):
        name = name.strip()
        if ":" not in name:
          name = name + ":latest"
        print(f"[INFO] Linking registry artifact: {name}")
        artifact = api.artifact(name)
        wandb.run.use_artifact(artifact)

  def _cleanup(self) -> None:
    """Close environment and finish W&B run."""
    env_close_fn = getattr(self.env, "close", None)
    if env_close_fn:
      env_close_fn()
    wandb.finish()

  def _init_policy(self) -> None:
    actor = build_actor(self.cfg, self._wm, self.device)
    actor.train_shared_decoder = self.cfg.train_shared_decoder
    if getattr(self.motion_cmd, "natural", None) is not None:
      names = self.motion.fk.joint_names
      ids = [
        i
        for i, name in enumerate(names)
        if any(x in name for x in ("shoulder", "elbow", "wrist"))
      ]
      if len(ids) != 14:
        raise ValueError("手臂目标需要背包 G1 的十四个肩肘腕关节")
      actor.register_buffer(
        "arm_ids", torch.tensor(ids, device=self.device), persistent=False
      )
      scale = self._dynamics.action_scale.reshape(self._num_actions)
      actor.register_buffer("arm_scale", scale[ids].detach(), persistent=False)
      if self.cfg.standing_pose:
        schedule = self.motion_cmd.reference.standing_schedule
        actor.standing_wrist_fraction = schedule.get("standing_wrist_fraction", 0.0)
        actor.wrist_columns = [ids.index(i) for i in self.motion_cmd.start_arms.wrists]
        actor.register_buffer("arm_offset", self._dynamics.action_offset.reshape(-1)[ids].detach(), persistent=False)
        actor.register_buffer("start_counts", torch.zeros(2, 2, device=self.device, dtype=torch.long), persistent=False)
      actor.arm_weight = self.cfg.arm_weight * self._representation.dt
      actor.arm_angle = self.motion_cmd.natural.arm_angle
      if self.cfg.full_body_weight:
        lower_body_ids = [i for i in range(len(names)) if i not in ids]
        if len(lower_body_ids) != 15 or len(names) != self._num_actions:
          raise ValueError("全身监督需要背包 G1 的十五个腿腰关节")
        actor.register_buffer(
          "lower_body_ids", torch.tensor(lower_body_ids, device=self.device), persistent=False
        )
        actor.register_buffer(
          "lower_body_scale", scale[lower_body_ids].detach(), persistent=False
        )
        actor.full_body_weight = self.cfg.full_body_weight * self._representation.dt
    self._active_task_specs = [
      ts for ts in actor.task_specs if self.cfg.slot_mix.get(ts.name, 0.0) > 0.0
    ]

    print("[INFO] Sim slot ranges:")
    for ts, (lo, hi) in zip(
      actor.task_specs, actor.slot_ranges(self.env.num_envs), strict=True
    ):
      print(f"  {ts.name}: [{lo}, {hi}) — goal_dim={ts.goal_dim}")
    critic_input_dim = (
      self._representation.rep_state_dim
      + self._num_goals
      + self._sim_context.output_dim
    )
    critic = build_mlp(
      critic_input_dim,
      self.cfg.critic_hidden_dims,
      output_dim=1,
    ).to(self.device)

    policy_cfg = self.cfg.policy

    world_env = WorldModelEnv
    if self._motion_warmstart is not None:
      actor.load_state_dict(
        torch.load(
          self._motion_warmstart / "actor.pt",
          map_location=self.device,
          weights_only=True,
        )
      )
      critic.load_state_dict(
        torch.load(
          self._motion_warmstart / "critic.pt",
          map_location=self.device,
          weights_only=True,
        )
      )
      if self._robust_cfg and not self.cfg.wm_only:
        actor.latent_noise_std = float(self._robust_cfg.get("latent_noise_std", 0.0))
      print(
        f"[INFO] Loaded actor.pt & critic.pt for motion warm-start "
        f"(latent_noise_std={actor.latent_noise_std})",
        flush=True,
      )
    if self._initialize_from is not None:
      actor.load_state_dict(self._load_initial("actor.pt"))
      if self._fixed_motion_actor or self.cfg.train_shared_decoder:
        actor.requires_grad_(False)
        actor.encoders["velocity"].requires_grad_(True)
        actor.decoder.requires_grad_(self.cfg.train_shared_decoder)
      critic.load_state_dict(self._load_initial("critic.pt"))
      world_env = VelocityWorldModelEnv
    if self._initialize_from is not None or self.cfg.velocity_distillation:
      critic = TaskValues(
        critic,
        self._representation.rep_state_dim,
        self._sim_context.output_dim,
        self.cfg.critic_hidden_dims,
        self.device,
        direction_dim=3 if getattr(self.motion_cmd, "direction_target", None) else 0,
      )
      if self._initialize_from is not None and self._restore_velocity_value:
        state = self._load_initial("velocity_critic.pt")
        old = state["0.weight"]
        if critic.tail == 7 and critic.velocity[0].in_features == old.shape[1] + 3:
          state["0.weight"] = torch.nn.functional.pad(old, (0, 3))
        critic.velocity.load_state_dict(state)

    self.wm_env = world_env(
      dynamics=self._dynamics,
      representation=self._representation,
      env=self.env,
      task_specs=self._active_task_specs
      if world_env is WorldModelEnv
      else self._active_task_specs[:1],
      history_length=self.cfg.history_length,
      termination_softness=self.cfg.termination_softness,
      velocity_distillation=self.cfg.velocity_distillation,
      share_reset_sensor=actor.encoder_uses_history("velocity"),
    )
    if self.cfg.full_body_weight:
      self.wm_env.full_body_supervision = True
    if self.cfg.full_body_phase_recheck:
      from supermimic.tasks.gait_pose import FootSupportGeometry

      self.wm_env.phase_geometry = FootSupportGeometry(
        self.motion_cmd.cfg.body_names, self.env.unwrapped.sim.mj_model, self.device
      )
    if self.cfg.support_pose_weight:
      from supermimic.tasks.gait_pose import SupportPoseReward

      pose = self.wm_env.support_pose = SupportPoseReward(
        self.motion_cmd, self.env.unwrapped.sim.mj_model, self.cfg.support_pose_weight,
        self.cfg.pelvis_foot_weight, self.cfg.upper_body_pose_weight,
        full_leg_joints=getattr(self.motion_cmd, "support_pose_full_leg", False),
        sole_height_scale=getattr(self.motion_cmd, "support_pose_sole_height_scale", 0.04),
        swing_leg_weight=getattr(self.motion_cmd, "support_pose_swing_leg_weight", 0.0),
        planted_speed_max=getattr(self.motion_cmd, "support_pose_planted_speed_max", 0.10),
        swing_speed_min=getattr(self.motion_cmd, "support_pose_swing_speed_min", 0.15),
        max_speed_m_s=getattr(self.motion_cmd, "support_pose_max_speed_m_s", 0.50),
      )
      print(
        f"[INFO] 支撑姿态参考有效帧 {pose.reference_frames}，权重 {pose.weight}"
        f"（单腿 {pose.joints_per_leg} 关节，摆动腿权重 {pose.swing_leg_weight}，"
        f"脚高尺度 {pose.sole_height_scale} m，支撑/摆动速限 {pose.planted_speed_max}/{pose.swing_speed_min}，"
        f"速度上限 {pose.max_speed_m_s} m/s）",
        flush=True,
      )
      if pose.pelvis_foot_weight or pose.upper_body_pose_weight:
        self.wm_env.max_velocity_reward += (
          pose.weight + pose.pelvis_foot_weight + pose.upper_body_pose_weight
        ) * self._representation.dt
      if pose.pelvis_foot_weight:
        print(f"[INFO] 骨盆与落脚参考奖励权重 {pose.pelvis_foot_weight}", flush=True)
      if pose.upper_body_pose_weight:
        print(f"[INFO] 上肢参考姿态奖励权重 {pose.upper_body_pose_weight}", flush=True)
    if torch.cuda.is_available():
      self.wm_env.step = torch.compile(self.wm_env.step)
      self.wm_env.reset = torch.compile(self.wm_env.reset)

    self._configure_reset_sampling()

    if self._initialize_from is not None or self.cfg.velocity_distillation:
      self.policy_learner = VelocityActorCritic(
        actor,
        critic,
        self.wm_env,
        policy_cfg,
        device=self.device,
        adam=True,
      )
      if actor.encoder_uses_history("velocity"):
        size = self.cfg.velocity_history_backward_batch_size
        if size < 2 or size % 2:
          raise ValueError("Velocity history backward batch size must be positive and even")
        self.policy_learner.max_rows_per_task_backward = size // 2
    elif isinstance(policy_cfg, ActorCriticPolicyLearnerCfg):
      self.policy_learner = ActorCriticPolicyLearner(
        actor,
        critic,
        self.wm_env,
        policy_cfg,
        device=self.device,
        adam=self._motion_warmstart is not None and self.cfg.motion_adam,
      )
    else:
      self.policy_learner = BpttPolicyLearner(
        actor, self.wm_env, policy_cfg, device=self.device
      )

  def _build_sim_obs_td(
    self,
    rep_state: torch.Tensor,
    aux_state: torch.Tensor,
    sim_actor_obs: torch.Tensor,
    motion_times: torch.Tensor,
    sim_ctx: torch.Tensor,
  ) -> TensorDict:
    proprio = self.cfg.actor_obs == "proprio"
    sensor = self._representation.compute_actor_sensor(
      rep_state,
      sim_ctx,
      aux_state=aux_state,
      sim_actor_obs=sim_actor_obs if proprio else None,
      noisy=proprio,
    )
    goals = {
      ts.name: ts.extract_training_goal(self.motion, motion_times, aux_state)
      for ts in self._active_task_specs
      if self._initialize_from is None or ts.name == "motion"
    }
    obs = build_actor_obs_td(goals, self._collection_history(sensor))
    if self._initialize_from is not None:
      return self.motion_cmd.apply_velocity(
        obs, self._representation.compute_wm_goal, aux_state
      )
    return obs

  def _configure_reset_sampling(self) -> None:
    self._sampler: ReturnSampler | None = None
    env_mode = self.motion_cmd.cfg.sampling_mode
    expected = (
      "external" if self.cfg.sampling_mode == "return" else self.cfg.sampling_mode
    )
    if env_mode != expected:
      raise RuntimeError(
        f"runner sampling_mode='{self.cfg.sampling_mode}' needs the motion command "
        f"in '{expected}' mode but the env was built with '{env_mode}'; resolve it "
        "into the env cfg before env creation ('external' also needs an mjlab with "
        "MotionCommand external-mode support)"
      )
    if self.cfg.sampling_mode != "return":
      return
    self._sampler = ReturnSampler(
      cfg=self.cfg.return_sampler,
      bin_count=self.motion_cmd.bin_count,
      frame_count=self.motion.time_step_total,
      num_envs=(
        self.motion_cmd.motion_count
        if self._initialize_from is not None
        else self.env.num_envs
      ),
      max_step_reward=self.wm_env.max_step_reward,
      device=self.device,
    )

  def step(self, trace_start=None) -> int:
    with torch.inference_mode():
      if self._hand_force_mgr is not None:
        ref_horiz_speed = torch.linalg.norm(
          self.motion.root_lin_vel_w[self.motion_cmd.time_steps.to(self.device), :2], dim=-1
        )
        self._hand_force_mgr.step(ref_horiz_speed=ref_horiz_speed)
      obs = self.env.get_observations()
      curr_states = obs["full_state"].to(self.device)
      sim_actor_obs = obs["actor"].to(self.device)
      if self._action_delay_queue is not None:
        sim_actor_obs = sim_actor_obs.clone()
        sim_actor_obs[:, -self._num_actions :] = self._last_policy_action

      # Pre-step frames; env.step() advances time_steps in place.
      motion_times = self.motion_cmd.time_steps.to(self.device).clone()

      rep_state = self._representation.represent(curr_states)
      aux_state = self._representation.extract_aux_state(curr_states)
      sim_ctx = self._sim_context.read(self.env.unwrapped)
      actor_td = self._build_sim_obs_td(
        rep_state, aux_state, sim_actor_obs, motion_times, sim_ctx
      )

      if self.cfg.wm_only:
        self.policy_learner.actor.eval()
      actions = self.policy_learner.actor(actor_td)
      if self.cfg.wm_only:
        explore_std = float(self._robust_cfg.get("wm_warmup_explore_std", 0.03))
        if explore_std > 0.0:
          actions = actions + explore_std * torch.randn_like(actions)
      policy_actions = actions
      exec_actions = (
        self._action_delay_queue.step(policy_actions)
        if self._action_delay_queue is not None
        else policy_actions
      )

      start_arms = getattr(self.motion_cmd, "start_arms", None)
      if start_arms is not None:
        cmd = self.motion_cmd
        phase, valid, angles, frame = start_arms.match(
          cmd.stance_cycle, cmd.age, curr_states[:, 3:7], curr_states[:, 36:39]
        )
        wrists = start_arms.wrists
        predicted = actions[:, wrists] * self._dynamics.action_scale.reshape(-1)[wrists] + self._dynamics.action_offset.reshape(-1)[wrists]
        measured = curr_states[:, 7:36][:, wrists]
        start_arms.record(phase, valid, predicted, measured)
        if trace_start is not None:
          trace_start(actor_td, curr_states, phase, valid, angles, frame, predicted, measured)
        sim_actor_obs = torch.where((phase > 0)[:, None], self._sim_history[:, -1], sim_actor_obs)
      extra_fields = {"sim_ctx": sim_ctx}
      if self._initialize_from is not None:
        self._record_motion_probe(actor_td, actions)
      if self._initialize_from is not None or self.cfg.velocity_distillation:
        exec_actions = exec_actions + 0.1 * torch.randn_like(exec_actions)
        policy_actions = exec_actions
      if self._initialize_from is not None:
        extra_fields.update(self.motion_cmd.replay_fields())
        source = extra_fields["velocity_source"][:, 0]
        if self.cfg.mixed_navigation:
          nav = self.motion_cmd.navigation
          nav.external_steps.scatter_add_(0, nav.family, (source[self.motion_cmd.motion_count:] == EXTERNAL).long())
        self._source_counts += torch.stack(
          ((source == REFERENCE).sum(), (source == EXTERNAL).sum())
        )
      if self._stores_actor_obs:
        extra_fields["actor_obs"] = sim_actor_obs

      next_obs, rewards, dones, extras = self._step_and_store(
        exec_actions,
        curr_states,
        actor_td=actor_td,
        extra_fields=extra_fields,
        policy_actions=policy_actions,
      )
      next_actor = next_obs["actor"].to(self.device)
      if self._action_delay_queue is not None:
        next_actor = next_actor.clone()
        next_actor[:, -self._num_actions :] = self._last_policy_action
        self._action_delay_queue.reset_mask(dones)
      if self._hand_force_mgr is not None:
        self._hand_force_mgr.reset_mask(dones)
      self._advance_sim_history(next_actor, dones)
      terminated = self.env.unwrapped.termination_manager.terminated
      self.logger.process_env_step(rewards, terminated, extras)

      if self._sampler is not None:
        # A failure on a step that also times out counts as the time-out.
        manager = self.env.unwrapped.termination_manager
        truncated = manager.time_outs.to(self.device, torch.bool)
        clip_end = manager.get_term("motion_end").to(self.device, torch.bool)
        motion_rows = slice(
          self.motion_cmd.motion_count if self._initialize_from is not None else None
        )
        weights = self._sampler.record(
          motion_times[motion_rows],
          rewards[motion_rows],
          (terminated.to(self.device, torch.bool) & ~truncated)[motion_rows],
          clip_end[motion_rows],
          (truncated & ~clip_end)[motion_rows],
        )
        if weights is not None:
          self.motion_cmd.set_sampling_distribution(weights)

    self._flush_normalization()
    return self.env.num_envs

  @property
  def _fixed_motion_actor(self) -> bool:
    return self._initialize_from is not None and not self.cfg.train_shared_decoder and (
      self.cfg.velocity_encoder_only or not self.cfg.velocity_history_encoder
    )

  def _update_actor_normalization(self, actor_inputs: tuple[TensorDict, ...]) -> None:
    self.policy_learner.actor.train()
    if self._fixed_motion_actor or self.cfg.train_shared_decoder:
      speed = slice(self.motion_cmd.motion_count, None)
      normalizer = self.policy_learner.actor.goal_normalizers["velocity"]
      for actor_td in actor_inputs:
        normalizer.update(actor_td["goal_velocity"][speed])
      return
    for actor_td in actor_inputs:
      self.policy_learner.actor.update_normalization(actor_td)

  def _record_motion_probe(self, inputs: TensorDict, actions: torch.Tensor) -> None:
    if self._motion_probe is None and not self._verified_first_update:
      actor = self.policy_learner.actor
      modules = [("velocity encoder", actor.encoders["velocity"])]
      if self.cfg.train_shared_decoder:
        modules.append(("shared decoder", actor.decoder))
      self._motion_probe = (
        inputs.clone(),
        actions[: self.motion_cmd.motion_count].clone(),
        [(name, module, [param.detach().clone() for param in module.parameters()])
         for name, module in modules],
      )

  @torch.no_grad()
  def _verify_first_update(self) -> None:
    if self._verified_first_update:
      return
    inputs, expected, initial = self._motion_probe
    actor = self.policy_learner.actor
    if self._fixed_motion_actor:
      actual = actor(inputs)[: self.motion_cmd.motion_count]
      torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    for name, module, before in initial:
      current = list(module.parameters())
      if not all(torch.isfinite(param).all().item() for param in current):
        raise RuntimeError(f"Non-finite {name} parameters after first update")
      if all(torch.equal(old, new) for old, new in zip(before, current, strict=True)):
        raise RuntimeError(f"The {name} did not update")
    self._motion_probe = None
    self._verified_first_update = True
    parts = " and ".join(name for name, _, _ in initial)
    print(f"[INFO] First {parts} update verified")

  def _policy_start(self) -> TensorDict:
    batch = self.cfg.policy.batch_size
    if self._initialize_from is None and not self.cfg.velocity_distillation:
      return sample_start(self.replay_buffer, self.cfg.history_length, batch)
    half = batch // 2
    num_motion = self.env.num_envs // 2
    indices = torch.randint(num_motion, (batch,), device=self.device)
    indices[half:] += num_motion
    natural = getattr(self.motion_cmd, "natural", None)
    if natural is not None:
      start = self.replay_buffer.natural_velocity_starts(
        self.cfg.history_length,
        batch,
        natural.motion_fraction,
        natural.reference_fraction,
      )
    else:
      start = sample_start(self.replay_buffer, self.cfg.history_length, batch, indices)
    if self.cfg.velocity_distillation:
      start["distillation_velocity"] = indices >= num_motion
    if self.external_matcher is not None:
      self.external_matcher.attach(start)
    return start

  def check_velocity_setup(self) -> None:
    """小规模走一次采集、匹配、展开与反向传播，只在内存中检查梯度。"""
    if self.external_matcher is None or self.motion_cmd.natural is None:
      raise ValueError("该检查用于扩充动作的速度训练")
    self.env.reset()
    if self._hand_force_mgr is not None:
      self._hand_force_mgr.reset_all()
    if self._action_delay_queue is not None:
      self._action_delay_queue.reset_all()
    self._last_policy_action.zero_()
    self._prev_policy_action.zero_()
    self._seed_sim_history()
    if self.cfg.standing_pose:
      from supermimic.runners.check_standing_start import check_standing_start
      check_standing_start(self)
      return
    for _ in range(self.cfg.history_length + 1):
      self.step()
    batch = self._policy_start()
    actor = self.policy_learner.actor
    obs = self.wm_env.reset(batch)
    for _ in range(self.cfg.policy.horizon):
      action = self.policy_learner._rollout_actor(obs)
      obs, reward, _ = self.wm_env.step(action)
      if not torch.isfinite(reward).all():
        raise RuntimeError("展开的奖励出现非有限值")
    value = self.policy_learner.critic(obs["critic"])
    loss = actor.auxiliary_loss().mean() - reward.mean() - value.mean()
    loss.backward()
    grads = [
      p.grad for p in actor.encoders["velocity"].parameters() if p.grad is not None
    ]
    if (
      not grads
      or not all(torch.isfinite(g).all() for g in grads)
      or not any(g.abs().max() > 0 for g in grads)
    ):
      raise RuntimeError("速度编码器梯度检查失败")
    matcher = self.external_matcher
    print(
      f"检查通过：{self.env.num_envs} 个环境，{len(matcher.reviewed)} 个自然候选，"
      f"{self.cfg.policy.horizon} 步展开，动作 {action.shape[-1]} 维，价值输入附加 {self.policy_learner.critic.tail - 4} 维。"
    )

  def _update_paper_lr(self, step: int) -> None:
    phase = min(step / 250_000, 1.0)
    multiplier = 0.03 + 0.97 * (1 + math.cos(math.pi * phase)) / 2
    optimizers = (
      (self.cfg.wm.lr, self.world_model_learner.optimizers),
      (self.cfg.policy.lr, self.policy_learner.actor_optimizers),
      (self.cfg.policy.lr, self.policy_learner.critic_optimizers),
    )
    for initial, group in optimizers:
      for optimizer in group:
        for params in optimizer.param_groups:
          params["lr"].fill_(initial * multiplier)

  def _retain_actor(self, log_dir: Path, completed: int) -> None:
    final = log_dir / "checkpoints" / f"round-{completed:06d}"
    pending = final.with_suffix(".pending")
    pending.mkdir(parents=True)
    torch.save(self.policy_learner.actor.state_dict(), pending / "actor.pt")
    metadata = {
      "step": completed - 1,
      "completed_rounds": completed,
      "task_id": self.task_id,
      "runner": asdict(self.cfg),
    }
    (pending / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    pending.rename(final)
    print(f"[INFO] 已保存第 {completed} 轮动作权重 {final}", flush=True)

  def _save_velocity_checkpoint(self, log_dir: Path, step: int, updates: int) -> None:
    root = log_dir / "checkpoints"
    root.mkdir(exist_ok=True)
    final = root / f"step-{step:06d}"
    write_dir = root / f"step-{step:06d}.pending"
    write_dir.mkdir()
    torch.save(self._wm.bundle(), write_dir / "world_model.pt")
    torch.save(self.policy_learner.actor.state_dict(), write_dir / "actor.pt")
    critic = self.policy_learner.critic
    torch.save(critic.motion.state_dict(), write_dir / "critic.pt")
    torch.save(critic.velocity.state_dict(), write_dir / "velocity_critic.pt")
    distill = self.cfg.velocity_distillation
    reference, external = (
      (step * (self.env.num_envs // 2), 0) if distill else self._source_counts.tolist()
    )
    count = reference + external
    metadata = {
      "initial_step": 0 if distill else self._initial_step,
      ("training_steps" if distill else "continuation_steps"): step,
      "physical_control_steps": step * self.env.num_envs,
      "updates": {
        "world_model": updates,
        "motion_critic": updates,
        "velocity_critic": updates,
        "velocity_encoder": updates,
      },
      "source_counts": {"reference": reference, "external": external},
      "source_fractions": {
        "reference": reference / count,
        "external": external / count,
      },
      "velocity_coordinates": SPEED_COORDINATES,
    }
    if self.cfg.train_shared_decoder:
      metadata["updates"]["shared_decoder"] = updates
    if distill or self.cfg.velocity_history_encoder:
      metadata["training_mode"] = "velocity_distillation" if distill else "velocity_reward"
      metadata["runner"] = asdict(self.cfg)
    stage = dict(self._current_stage, steps=step, total_steps=metadata["initial_step"]+step,
                 checkpoint=str(final.resolve()))
    history = [*self._parent_history, stage]
    metadata["training_history"] = history
    write_history(write_dir / "训练历程.md", history)
    if self.cfg.velocity_history_encoder:
      metadata["initialize_from"] = str(self._initialize_from)
      if self.cfg.standing_pose:
        metadata["standing_start"] = self.motion_cmd.start_arms.report(self.policy_learner.actor.start_counts)
      if self.external_matcher is not None:
        metadata["external_motion_matches"] = self.external_matcher.report()
      if self.cfg.mixed_navigation:
        metadata["external_command_steps"] = dict(zip(
          ("walk_stop", "combined", "long_straight"), self.motion_cmd.navigation.external_steps.tolist(), strict=True
        ))
      if self.cfg.expanded_phase == "palm":
        metadata["slow_cruise_counts_exact_adjacent"] = self.motion_cmd.slow_counts.tolist()
      if getattr(self.motion_cmd, "hand_clearance", None) is not None:
        metadata["hand_clearance"] = self.motion_cmd.hand_clearance.report()
      if getattr(self.motion_cmd, "upper_body_prior", None) is not None:
        metadata["upper_body_prior"] = self.motion_cmd.upper_body_prior.report()
      if getattr(self.motion_cmd, "stance_width_prior", None) is not None:
        metadata["stance_width_prior"] = self.motion_cmd.stance_width_prior.report()
      if getattr(self.motion_cmd, "foot_clearance_prior", None) is not None:
        metadata["foot_clearance_prior"] = self.motion_cmd.foot_clearance_prior.report()
      if getattr(self.motion_cmd, "running_posture_prior", None) is not None:
        metadata["running_posture_prior"] = self.motion_cmd.running_posture_prior.report()
      metadata["torso_roll_weight"] = float(getattr(self.motion_cmd, "torso_roll_weight", 4.0))
      if getattr(self.motion_cmd, "action_rate_cfg", None) is not None:
        metadata["velocity_action_rate"] = dict(self.motion_cmd.action_rate_cfg)
      if self.cfg.velocity_gait_weight:
        metadata["gait_targets"] = self.motion_cmd.cfg.gait_targets
        metadata["gait_matched_physical_steps"] = self.motion_cmd.gait.physical_matches.item()
      if self.cfg.support_pose_weight:
        pose = self.wm_env.support_pose
        metadata["support_pose"] = {
          "reference_frames": pose.reference_frames,
          "eligible_rollout_steps": pose.total.item(),
          "matched_rollout_steps": pose.matched.item(),
          "full_leg_joints": pose.full_leg_joints,
          "sole_height_scale": pose.sole_height_scale,
          "swing_leg_weight": pose.swing_leg_weight,
          "planted_speed_max": pose.planted_speed_max,
          "swing_speed_min": pose.swing_speed_min,
        }
        if pose.pelvis_foot_weight:
          metadata["support_pose"]["pelvis_foot_weight"] = pose.pelvis_foot_weight
        if pose.upper_body_pose_weight:
          metadata["support_pose"]["upper_body_pose_weight"] = pose.upper_body_pose_weight
      if self.cfg.straight_heading_weight:
        metadata["straight_heading_physical_windows"] = self.motion_cmd.heading_windows.item()
    if distill or self.cfg.velocity_history_encoder:
      export_velocity_as_onnx(
        self.policy_learner.actor, self.env.unwrapped, str(write_dir),
        self.cfg.run_name or self.task_id, "policy_velocity.onnx",
        self._representation.proprio_term_widths(self._num_actions),
        training_history=history,
      )
    (write_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    write_dir.rename(final)
    print(f"[INFO] Saved velocity checkpoint: {final}")

  def _update_motion_cosine_lr(self, step: int) -> None:
    phase = min(step / max(1, self.cfg.max_iterations), 1.0)
    multiplier = 0.10 + 0.90 * (1.0 + math.cos(math.pi * phase)) / 2.0
    groups = [(self.cfg.wm.lr, self.world_model_learner.optimizers)]
    if not self.cfg.wm_only:
      groups.append((self.cfg.policy.lr, self.policy_learner.actor_optimizers))
      critic_opts = getattr(self.policy_learner, "critic_optimizers", None)
      if critic_opts is not None:
        groups.append((self.cfg.policy.lr, critic_opts))
    for initial, group in groups:
      for optimizer in group:
        for params in optimizer.param_groups:
          lr = params["lr"]
          if isinstance(lr, torch.Tensor):
            lr.fill_(initial * multiplier)
          else:
            params["lr"] = initial * multiplier

  def _save_motion_checkpoint(self, log_dir: Path, step: int) -> None:
    root = log_dir / "checkpoints"
    root.mkdir(exist_ok=True)
    final = root / f"step-{step:06d}"
    write_dir = root / f"step-{step:06d}.pending"
    write_dir.mkdir()
    torch.save(self._wm.bundle(), write_dir / "world_model.pt")
    torch.save(self.policy_learner.actor.state_dict(), write_dir / "actor.pt")
    critic = getattr(self.policy_learner, "critic", None)
    if critic is not None:
      torch.save(critic.state_dict(), write_dir / "critic.pt")
    metadata = {
      "training_mode": "motion_wm_warmup" if self.cfg.wm_only else "motion_robust_finetune",
      "motion_warmstart": str(self._motion_warmstart),
      "step": step,
      "physical_control_steps": step * self.env.num_envs,
      "sim_context": [s.name for s in self._sim_context.specs],
      "sim_context_dim": self._sim_context.output_dim,
      "runner": asdict(self.cfg),
      "robust_base_cfg": self._robust_cfg,
    }
    (write_dir / "metadata.json").write_text(
      json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_dir.rename(final)
    print(f"[INFO] Saved motion checkpoint: {final}", flush=True)

  def run(self) -> None:
    log_dir = self._create_log_dir()
    if self._initialize_from is not None or self.cfg.velocity_distillation:
      self._parent_history = parent_history(self._initialize_from, self.cfg.parent_training_record)
      self._current_stage = current_stage(asdict(self.cfg), self._initialize_from,
                                          getattr(self, "_initial_step", 0), log_dir)
      write_history(log_dir / "本次启动.md", [*self._parent_history,self._current_stage])
    if self.cfg.expanded_design:
      settings = json.loads(Path(self.cfg.expanded_design).read_text())
      (log_dir / "训练参数.json").write_text(
        json.dumps(settings, ensure_ascii=False, indent=2) + "\n"
      )
    self._init_wandb(log_dir)

    self.env.reset()
    if self._hand_force_mgr is not None:
      self._hand_force_mgr.reset_all()
    if self._action_delay_queue is not None:
      self._action_delay_queue.reset_all()
    self._last_policy_action.zero_()
    self._prev_policy_action.zero_()
    self._seed_sim_history()

    print(f"[INFO] Starting training loop for {self.cfg.max_iterations} iterations...")

    should_train = Ratio(
      self.env.num_envs
      / self.cfg.wm.num_batches
      / self.cfg.wm.batch_size
      / self.cfg.wm.horizon
      * self.cfg.replay_ratio
    )

    num_collected_steps = 0
    start_time = time.time()
    wm_learn_time = 0.0
    policy_learn_time = 0.0
    loss_dict: dict[str, torch.Tensor] = {}
    log_count = 0
    velocity_updates = 0
    paper_velocity_run = self._initialize_from is not None or self.cfg.velocity_distillation
    model_window = self.cfg.wm.horizon + int(self.cfg.velocity_distillation)
    uploader = ThreadPoolExecutor(max_workers=1)
    upload: Future | None = None

    for step in range(self.cfg.max_iterations):
      num_collected_steps += self.step()

      for _ in range(should_train(step)):
        if self.replay_buffer.num_transitions < model_window:
          continue

        data = (
          self.replay_buffer.sample(model_window, self.cfg.wm.batch_size)
          for _ in range(self.cfg.wm.num_batches)
        )
        starts = (self._policy_start() for _ in range(self.cfg.policy.num_batches))
        if paper_velocity_run:
          self._update_paper_lr(step)
        elif self._motion_warmstart is not None and not self.cfg.wm_only and self.cfg.motion_cosine_lr:
          self._update_motion_cosine_lr(step)

        start_wm_time = time.time()
        wm_logs = self.world_model_learner.update(data)
        wm_learn_time += time.time() - start_wm_time

        if self.cfg.wm_only:
          policy_logs = {}
        else:
          start_policy_time = time.time()
          policy_logs = self.policy_learner.update(starts)
          policy_learn_time += time.time() - start_policy_time
        if paper_velocity_run:
          velocity_updates += 1
          if self.external_matcher is not None and (velocity_updates == 1 or velocity_updates % 100 == 0):
            print(f"[INFO] External motion update {velocity_updates}: {json.dumps(self.external_matcher.report())}", flush=True)
        if self._initialize_from is not None:
          self._verify_first_update()

        loss_dict.update(wm_logs)
        loss_dict.update(policy_logs)

      if step % self.cfg.log_interval == 0:
        if self.cfg.standing_pose:
          stats = self.motion_cmd.start_arms.report(self.policy_learner.actor.start_counts)
          print("[起步采样]", step + 1, json.dumps(stats), flush=True)
        elapsed_time = time.time() - start_time
        total_train_time = wm_learn_time + policy_learn_time
        collect_time = elapsed_time - total_train_time

        self.logger.log(
          it=log_count,
          total_it=self.cfg.max_iterations // self.cfg.log_interval,
          collect_time=collect_time,
          wm_learn_time=wm_learn_time,
          policy_learn_time=policy_learn_time,
          loss_dict=loss_dict,
          num_collected_steps=num_collected_steps,
        )

        log_count += 1
        start_time = time.time()
        wm_learn_time = 0
        policy_learn_time = 0
        num_collected_steps = 0

      completed = step + 1
      if completed in self.cfg.retain_actor_rounds:
        self._retain_actor(log_dir, completed)
      if paper_velocity_run:
        if (
          completed % self.cfg.save_interval == 0
          or completed == self.cfg.max_iterations
        ):
          self._save_velocity_checkpoint(log_dir, completed, velocity_updates)
        continue
      if self._motion_warmstart is not None:
        if (
          completed % self.cfg.save_interval == 0
          or completed == self.cfg.max_iterations
        ):
          self._save_motion_checkpoint(log_dir, completed)
        continue

      if step % self.cfg.save_interval == 0:
        assert wandb.run is not None  # _init_wandb ran before the loop
        # The previous version must be logged before its files are overwritten.
        if upload is not None:
          upload.result()
        world_model_path = str(log_dir / "world_model.pt")
        actor_path = str(log_dir / "actor.pt")
        torch.save(self._wm.bundle(), world_model_path)
        torch.save(self.policy_learner.actor.state_dict(), actor_path)
        checkpoint_files = [world_model_path, actor_path]
        critic = getattr(self.policy_learner, "critic", None)
        if critic is not None:
          critic_path = str(log_dir / "critic.pt")
          torch.save(critic.state_dict(), critic_path)
          checkpoint_files.append(critic_path)
        # Skip ONNX export on huge datasets.
        if (
          self._representation.actor_obs_mode == "proprio"
          and self.motion.time_step_total <= 15_000
        ):
          checkpoint_files += export_actor_as_onnx(
            actor=self.policy_learner.actor,
            env=self.env.unwrapped,
            path=str(log_dir),
            run_name=wandb.run.name,
            term_widths=self._representation.proprio_term_widths(self._num_actions),
          )
        upload = uploader.submit(log_model_artifact, checkpoint_files)

    uploader.shutdown()
    self._cleanup()
