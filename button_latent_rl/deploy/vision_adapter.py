"""读取已有视觉结果中的锚定水平骨盆坐标。"""

import json
import numpy as np


def anchor_target(path):
    with path.open() as stream:
        anchored = [
            r["vision"]["anchor_horiz_xyz"]
            for line in stream
            if (r := json.loads(line)).get("event") == "vision_detected"
        ]
    if not anchored:
        raise ValueError("记录中缺少锚定水平骨盆坐标")
    target = np.asarray(anchored[-1], dtype=float)
    if target.shape != (3,) or not np.isfinite(target).all():
        raise ValueError("视觉目标需要三个有限坐标")
    return target
