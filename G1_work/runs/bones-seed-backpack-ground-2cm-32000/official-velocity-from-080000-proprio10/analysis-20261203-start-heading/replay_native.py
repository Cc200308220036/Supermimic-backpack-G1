"""以现有导出模型重放连续导航，补存目标关节角和实际状态。"""
import json
import numpy as np
import mujoco
import onnx
from onnx.reference import ReferenceEvaluator
from analyze_assets import OUT, EXPERIMENT, gait, write
from replay_cruise import weights


def main():
    model, c, feet = gait.scene()
    session = ReferenceEvaluator(onnx.load(str(weights()["heading10000"] / "policy_velocity.onnx")))
    goals, phases = gait.navigation()
    with np.load(gait.STANDING_POSE) as stance:
        d = gait.load_start(model, c, stance, 0, False)
    history = np.tile(c.sensor(d, gait.rotation(d.qpos[3:7]), np.zeros(model.nu)), (10, 1))
    poses, qvels, actions, targets, velocities = [d.qpos.copy()], [d.qvel.copy()], [], [], []
    for goal in goals:
        features = [x.ravel() for x in np.split(history, [3,6,35,64], axis=1)]
        obs = np.concatenate([*features, goal]).astype(np.float32)[None]
        action = session.run(["actions"], {"obs":obs})[0][0]
        target = c.offset + c.scale*action
        d.ctrl[c.ctrl] = target
        mujoco.mj_step(model, d, nstep=4)
        mujoco.mj_forward(model, d)
        rot = gait.rotation(d.qpos[3:7])
        history[:-1] = history[1:]
        history[-1] = c.sensor(d, rot, action)
        direction = rot[:2,0]/np.linalg.norm(rot[:2,0])
        vx,vy = d.qvel[:2]
        velocities.append([direction@[vx,vy],direction@[vy,-vx],(rot@d.qvel[3:6])[2]])
        poses.append(d.qpos.copy()); qvels.append(d.qvel.copy())
        actions.append(action); targets.append(target)
    qpos = np.array(poses)
    old = np.load(EXPERIMENT / "navigation-heading-10000/evaluation/step-010000-replay.npz")
    np.savez_compressed(OUT / "latest-native-detail.npz", qpos=qpos, qvel=np.array(qvels),
        action=np.array(actions), target=np.array(targets), velocity=np.array(velocities), goals=goals, phases=phases)
    difference = np.max(abs(qpos-old["qpos"]),axis=1)
    report = dict(max_qpos_difference=float(difference.max()),
        first_7_seconds_max_qpos_difference=float(difference[:351].max()),
        frames=len(qpos), joint_names=c.layout["joint_names"], action_scale=c.scale.tolist(),
        action_offset=c.offset.tolist(), sensor_input=session.input_names)
    write("native-replay-comparison.json",report)
    print(json.dumps(report,ensure_ascii=False),flush=True)


if __name__ == "__main__":
    main()
