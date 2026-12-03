"""在速度控制模式下，比较部署模型的连续导航与示范配对回放。"""
import json
from pathlib import Path

import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator

from evaluate_speed import OUT, paths, write_report
import evaluate_gait as gait


def paired_inputs(model, controller):
    base = OUT.parents[1]
    packed = base.parent / "official-velocity-distillation/packed"
    arr = {f.stem: np.load(f, mmap_mode="r") for f in packed.glob("*.npy")}
    assert json.loads((packed/"joint_names.json").read_text()) == controller.layout["joint_names"]
    names = json.loads((packed/"motion_names.json").read_text())
    sources = json.loads((base/"evaluation/paired-gait-065000.json").read_text())["cases"]
    excluded = json.loads((base/"gait-comparison/gait-targets.json").read_text())["excluded_sources"]
    assert {r["source"] for r in sources} == set(excluded) and len(sources) == 12
    for row in sources:
        start = row["packed_start"]
        clip = np.searchsorted(arr["motion_ends"], start, side="right")
        lo = arr["motion_ends"][clip-1] if clip else 0
        hi = arr["motion_ends"][clip]
        assert names[clip].rsplit("@",1)[0] == row["source"] and start+100 <= hi
        idx = np.arange(start, start+100)
        window = np.clip(idx[:,None] + np.arange(-12,13), lo, hi-1)
        w,x,y,z = arr["root_quat_w"][window].transpose(2,0,1)
        yaw = np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
        vx,vy = arr["root_lin_vel_w"][window,:2].transpose(2,0,1)
        command = np.stack([np.cos(yaw)*vx+np.sin(yaw)*vy, -np.sin(yaw)*vx+np.cos(yaw)*vy,
                            arr["root_ang_vel_w"][window,2]],axis=-1).mean(axis=1)
        reference = np.zeros((100,model.nq))
        reference[:,:3], reference[:,3:7], reference[:,controller.qpos] = (
            arr["root_pos_w"][idx],arr["root_quat_w"][idx],arr["joint_pos"][idx])
        yield row["source"], arr, start, command, reference


def main(weights=None, output=OUT):
    model,c,feet = gait.scene()
    goals, phases = gait.navigation()
    inputs = list(paired_inputs(model,c))
    if weights is None:
        weights = paths()
    for label,p in weights.items():
        graph = onnx.load(str(p/"policy_velocity.onnx"))
        onnx.checker.check_model(graph)
        props = {v.key:v.value for v in graph.metadata_props}
        assert props["joint_names"].split(",") == c.layout["joint_names"]
        assert props["velocity_coordinates"] == "heading_xy_world_yaw"
        assert props["observation_names"] == "projected_gravity,base_ang_vel,joint_pos,joint_vel,actions,command"
        session = ReferenceEvaluator(graph)
        with np.load(gait.STANDING_POSE) as stance:
            d = gait.load_start(model,c,stance,0,False)
            nav = gait.run(model,c,feet,d,session,goals)
        saved = {k:nav[k] for k in ("qpos","velocity","force")}
        result = dict(model=str(p/"policy_velocity.onnx"), navigation=gait.nav_metrics(model,nav,phases,goals),
                      navigation_steps=len(nav["velocity"]), paired=[])
        for i,(name,arr,start,command,ref) in enumerate(inputs):
            d = gait.load_start(model,c,arr,start,True)
            trial = gait.run(model,c,feet,d,session,command)
            posture = trial["qpos"][:-1]
            np.testing.assert_allclose(posture[0],ref[0],atol=1e-7)
            result["paired"].append(dict(source=name, start=int(start), command_mean=command.mean(0).tolist(),
                fell=trial["fell"], steps=len(posture), reference=gait.joint_stats(model,ref),
                measured=gait.joint_stats(model,posture), slip_m_s=float(trial["slip"].mean()),
                tilt_deg=float(trial["tilt"].mean())))
            if i<3:
                saved[f"reference{i}"],saved[f"clip{i}"]=ref,posture
        np.savez_compressed(output/(label+"-replay.npz"), **saved)
        write_report(output/(label+"-posture.json"), result)
        print(label, "导航和步态完成", flush=True)


if __name__ == "__main__":
    main()
