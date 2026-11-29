"""运行筛选后的背包数据训练，保留原单卡作业前 32000 轮的学习率。"""

import json
import os
from pathlib import Path
import sys
from unittest.mock import patch


def main():
    run = Path(__file__).resolve().parent
    root = run.parent.parent
    sys.path.insert(0, str(root))
    from training.p4_config import configure_process

    dataset = run / "data"
    config = json.loads((dataset / "config.json").read_text())
    if (config["seed"] != 42 or config["training_precision"] != "tf32"
            or config["mujoco_solver"] != {"iterations": 30, "ls_iterations": 50}):
        raise ValueError("新数据包的种子、计算精度或物理解算器与对照作业存在差异")

    output = run / "formal"
    output.mkdir(exist_ok=False)
    temporary = output / "tmp"
    temporary.mkdir()
    os.environ["TMPDIR"] = str(temporary)
    cache = run / "cache"
    configure_process(output, warp_cache=cache / "warp-cache", compiler_cache=cache)
    os.chdir(output)

    from training import paper_training
    from training.fs2_capacity import run_capacity

    with patch.object(paper_training, "TOTAL_ROUNDS", 32_000):
        run_capacity(output, dataset, checkpoint=None, paper=True)


if __name__ == "__main__":
    main()
