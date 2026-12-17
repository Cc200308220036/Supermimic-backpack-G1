"""从标定中/高位参考动作生成首帧对齐的 29 轴全身与骨盆相对旋转潜变量锚点资产。"""

import argparse
from pathlib import Path

import mujoco
import numpy as np

from env.latent_decoder_action import joint_rows

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "configs/mid_high_anchor.npz"
DEFAULT_REF_DIR = ROOT / "runs/standing-form-14500"
ARMS_ASSET = ROOT / "configs/mid_high_arms.npz"


def build_anchor(ref_dir=DEFAULT_REF_DIR, output=DEFAULT_OUT):
    with np.load(ARMS_ASSET, allow_pickle=False) as arms_ref:
        dt = float(arms_ref["dt"])
        events = arms_ref["events"].copy()
        targets = arms_ref["targets"].astype(np.float32).copy()
        arm_frames = arms_ref["arms"]
        lower_frames = arms_ref["lower_body"]
        arm_names = arms_ref["names"].tolist()
        lower_names = arms_ref["lower_names"].tolist()

    expected_names = [r["joint_name"] for r in joint_rows()]
    assert lower_names + arm_names == expected_names
    max_len = arm_frames.shape[1]

    joints = np.zeros((2, max_len, 29), dtype=np.float32)
    jvel = np.zeros((2, max_len, 29), dtype=np.float32)
    rel_quat = np.zeros((2, max_len, 4), dtype=np.float32)

    for i in range(2):
        with np.load(Path(ref_dir) / f"ref-{i}.npz", allow_pickle=False) as ref:
            assert ref["names"].tolist() == expected_names
            q = ref["q"]
            pos = ref["pos"]
            T = len(q)
            np.testing.assert_allclose(q[:, pos[:15]], lower_frames[i, :T], atol=1e-5)
            np.testing.assert_allclose(q[:, pos[15:]], arm_frames[i, :T], atol=1e-5)
            j = q[:, pos].astype(np.float32)
            jv = np.zeros_like(j)
            jv[:-1] = np.diff(j, axis=0) / dt
            jv[-1] = 0.0

            # 相对首帧的骨盆旋转四元数 R_0^T @ R_t，保证 t=0 恒为单位旋转。
            m0 = np.empty(9)
            mujoco.mju_quat2Mat(m0, q[0, 3:7].astype(float))
            R0_T = m0.reshape(3, 3).T
            quats = np.zeros((T, 4), dtype=np.float32)
            for k in range(T):
                mk = np.empty(9)
                mujoco.mju_quat2Mat(mk, q[k, 3:7].astype(float))
                R_delta = R0_T @ mk.reshape(3, 3)
                qk = np.empty(4)
                mujoco.mju_mat2Quat(qk, R_delta.ravel())
                if k > 0 and np.dot(qk, quats[k - 1]) < 0:
                    qk = -qk
                quats[k] = qk.astype(np.float32)

            joints[i, :T] = j
            joints[i, T:] = j[-1]
            jvel[i, :T] = jv
            rel_quat[i, :T] = quats
            rel_quat[i, T:] = quats[-1]

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        joints=joints,
        jvel=jvel,
        rel_quat=rel_quat,
        events=events,
        targets=targets,
        names=np.array(expected_names),
        dt=np.array(dt, dtype=np.float64),
    )
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ref-dir", type=Path, default=DEFAULT_REF_DIR)
    p.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = p.parse_args()
    out = build_anchor(args.ref_dir, args.output)
    print("已生成参考潜变量锚点资产:", out)
