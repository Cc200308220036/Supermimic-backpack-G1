"""注册背包 G1，将训练参数交给独立检出的官方 SuperMimic 入口。"""

import os
from pathlib import Path
import sys


def main():
    work = Path(__file__).resolve().parents[1]
    checkout = work.parent / "official-upstream"
    sources = [(checkout / name / "src").resolve(strict=True)
               for name in ("supermimic", "mjlab_research")]
    sys.path[:0] = [str(path) for path in (*sources, work)]

    # 官方入口在当前目录写日志；模型产物和实验记录保存在本机。
    os.environ["WANDB_MODE"] = "offline"
    os.environ["WANDB_BASE_URL"] = "http://127.0.0.1:9"
    os.environ["MUJOCO_GL"] = "egl"

    import mjlab
    import supermimic
    from supermimic.scripts.train import main as train
    from training.backpack_task import TASK_ID, register_backpack_task

    for module, source in zip((supermimic, mjlab), sources, strict=True):
        if not Path(module.__file__).resolve().is_relative_to(source):
            raise RuntimeError(f"请检查 {module.__name__} 的源码路径：{module.__file__}")
    robot = (work.parent / "g1_backpack_mjlab/xmls/g1.xml").resolve(strict=True)
    motions = (work / "runs/bones-seed-backpack-ground-2cm-32000/data/packed").resolve(strict=True)
    register_backpack_task(robot)
    # 背包接触求解使用 30 次主迭代和 50 次线搜索，与训练轮数独立。
    sys.argv[1:1] = [
        TASK_ID, "--motion-file", str(motions), "--device", "cuda:0",
        "--env.sim.mujoco.iterations", "30", "--env.sim.mujoco.ls-iterations", "50",
        "--runner.slot-mix.motion", "0.5", "--runner.slot-mix.velocity", "0.5",
        "--runner.save-interval", "5000",
    ]
    print(f"官方训练源码 {supermimic.__file__}\n背包模型 {robot}\n动作目录 {motions}", flush=True)
    train()


if __name__ == "__main__":
    main()
