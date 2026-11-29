"""Register the backpack variant alongside the upstream SuperMimic G1 task."""

from functools import partial
from pathlib import Path

import mjlab.tasks  # noqa: F401
import mujoco
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.tasks.registry import load_rl_cfg, register_mjlab_task
from supermimic.tasks.env_cfgs import gencoord_env_cfg

TASK_ID = "SuperMimic-GenCoord-G1-Backpack"
PHYSICS_DT = 0.005
DECIMATION = 4


def backpack_env_cfg(robot_xml: Path, *, play: bool = False) -> ManagerBasedRlEnvCfg:
    """Use the backpack MJCF with the stock G1 tracking scene and controls."""
    robot_xml = robot_xml.resolve(strict=True)
    cfg = gencoord_env_cfg(play=play)
    cfg.scene.entities["robot"].spec_fn = partial(
        mujoco.MjSpec.from_file, str(robot_xml)
    )
    cfg.sim.mujoco.timestep = PHYSICS_DT
    cfg.decimation = DECIMATION
    return cfg


def register_backpack_task(robot_xml: Path) -> None:
    """Register train and play configurations for the supplied backpack asset."""
    register_mjlab_task(
        task_id=TASK_ID,
        env_cfg=backpack_env_cfg(robot_xml),
        play_env_cfg=backpack_env_cfg(robot_xml, play=True),
        rl_cfg=load_rl_cfg("Mjlab-Tracking-Flat-Unitree-G1"),
    )
