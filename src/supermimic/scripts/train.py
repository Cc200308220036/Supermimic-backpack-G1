"""Script to train World Model using SuperMimicRunner."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import mjlab.tasks  # noqa: F401
import mujoco
import tyro
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.tasks.registry import list_tasks, load_env_cfg

import supermimic.tasks  # noqa: F401
from supermimic.runners.supermimic_runner import SuperMimicRunner, SuperMimicRunnerCfg
from supermimic.scripts.train_utils import (
  create_env,
  download_registry_motions,
  setup_device,
)
from supermimic.tasks.velocity import configure_velocity_env


@dataclass
class TrainConfig:
  env: ManagerBasedRlEnvCfg
  runner: SuperMimicRunnerCfg

  # Experiment & Environment
  num_envs: int = 4096
  device: str | None = None
  registry_name: str | None = "supermimic/wandb-registry-motions/lafan_run1_subject5"
  motion_file: str | None = None
  robot_xml: str | None = None
  initialize_from: str | None = None
  velocity_reference_index: str | None = None
  velocity_gait_targets: str | None = None

  @staticmethod
  def from_task(task_id: str) -> "TrainConfig":
    env_cfg = load_env_cfg(task_id, play=False)
    return TrainConfig(
      env=env_cfg,
      runner=SuperMimicRunnerCfg(),
    )


def main() -> None:
  # Parse first argument to choose the task.
  all_tasks = list_tasks()
  chosen_task, remaining_args = tyro.cli(
    tyro.extras.literal_type_from_choices(all_tasks),
    add_help=False,
    return_unknown_args=True,
    config=mjlab.TYRO_FLAGS,
  )
  args = tyro.cli(
    TrainConfig,
    args=remaining_args,
    default=TrainConfig.from_task(chosen_task),
    config=mjlab.TYRO_FLAGS,
  )

  device = setup_device(args.device)
  print(f"[INFO] Loading environment: {chosen_task}")

  if args.motion_file:
    # Local motions handed straight to MotionLoader (globs/concatenates).
    if "," in args.motion_file:
      args.env.commands["motion"].motion_file = [
        os.path.expanduser(p.strip()) for p in args.motion_file.split(",")
      ]
    else:
      args.env.commands["motion"].motion_file = os.path.expanduser(args.motion_file)
    args.registry_name = None  # avoid linking a stale registry artifact for lineage
    print(f"[INFO] Using local motion file: {args.motion_file}")
  else:
    motion_file = download_registry_motions(args.registry_name)
    if motion_file is not None:
      args.env.commands["motion"].motion_file = motion_file

  # Auto-detect representation from task_id if not explicitly set
  if "MaxCoord" in chosen_task and args.runner.representation == "gencoord":
    args.runner.representation = "maxcoord"
    print("[INFO] Auto-detected maxcoord representation from task_id")

  args.env.commands["motion"].sampling_mode = (
    "external" if args.runner.sampling_mode == "return" else args.runner.sampling_mode
  )
  if args.runner.velocity_distillation:
    args.env.commands["motion"].sampling_bin_seconds = 1.0

  if args.robot_xml:
    xml = Path(args.robot_xml).expanduser().resolve(strict=True)
    args.env.scene.entities["robot"].spec_fn = partial(
      mujoco.MjSpec.from_file, str(xml)
    )
  if (args.initialize_from is None) != (args.velocity_reference_index is None):
    raise ValueError("Use --initialize-from and --velocity-reference-index together")
  weight = args.runner.velocity_gait_weight
  heading = args.runner.straight_heading_weight
  if not math.isfinite(heading) or heading < 0 or (heading and not args.runner.mixed_navigation):
    raise ValueError("Straight-heading weight must be finite, nonnegative and used with mixed navigation")
  if args.runner.mixed_navigation and not args.runner.navigation_commands:
    raise ValueError("Mixed navigation requires scheduled navigation commands")
  if bool(args.runner.external_motion_manifest) != bool(args.runner.external_motion_holdout):
    raise ValueError("External motion matching needs a source manifest and holdout list")
  if args.runner.external_motion_manifest and not (
    args.runner.navigation_commands and args.runner.latent_bc_weight > 0
  ):
    raise ValueError("External motion matching requires navigation commands and latent alignment")
  if args.runner.navigation_commands and not (
    args.velocity_reference_index and args.runner.actor_obs == "proprio" and args.runner.history_length == 10
    and args.env.seed is not None and args.runner.max_iterations > 0
  ):
    raise ValueError("Navigation commands require seeded ten-frame velocity continuation")
  if not math.isfinite(weight) or weight < 0:
    raise ValueError("Velocity gait weight must be finite and nonnegative")
  if weight and not (args.velocity_reference_index and args.velocity_gait_targets and args.runner.history_length == 10):
    raise ValueError("Gait supervision requires ten-frame velocity continuation and gait targets")
  if args.velocity_reference_index:
    reference = Path(args.velocity_reference_index).expanduser().resolve(strict=True)
    configure_velocity_env(
      args.env, str(reference), per_frame_heading=args.runner.history_length == 10,
      gait_targets=args.velocity_gait_targets, gait_weight=weight,
      navigation_steps=args.runner.max_iterations if args.runner.navigation_commands else 0,
      mixed_navigation=args.runner.mixed_navigation,
      straight_heading_weight=heading,
    )

  env = create_env(args.env, args.num_envs, device)

  # Init Runner
  runner = SuperMimicRunner(
    env=env,
    cfg=args.runner,
    task_id=chosen_task,
    registry_name=args.registry_name,
    device=device,
    initialize_from=args.initialize_from,
  )

  runner.run()


if __name__ == "__main__":
  main()
