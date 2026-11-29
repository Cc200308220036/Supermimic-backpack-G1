"""在相同动作、按钮和恒定站姿上对比两份 32,000 轮权重。"""

import json
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np


OUT = Path(__file__).resolve().parent
PROJECT = next(p for p in OUT.parents if p.name == "G1_work")
OLD = PROJECT / "runs/bones-seed-paper-129514-20261127"
OLD_EVAL = OLD / "task-evaluation-20-20261128"
OLD_TRAIN = OLD / "formal-from-scratch-320000-tf32-solver30-50"
NEW_TRAIN = OUT.parent / "formal"
CKPT = "checkpoints/iter-031999"
ROUND = "round-032000.json"
BUTTONS = ("button-press", "button-press-mirrored")
TASKS = ("walk", "run", "weight_shift", "button")
MOTION_ARRAYS = ("root_pos_w", "root_quat_w", "joint_pos", "joint_vel", "root_lin_vel_w", "root_ang_vel_w")


def read(path):
    return json.loads(path.read_text())


def save(path, result):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def clip_name(row):
    return row["clip_id"].split(":")[-1]


def training_members(library, clips):
    by_id = {clip_name(row): row for row in clips}
    matches = {}
    with library.open() as stream:
        for row in map(json.loads,stream):
            key = clip_name(row)
            if key not in by_id:
                continue
            test_path = Path(by_id[key]["path"]).resolve(strict=True)
            train_path = (PROJECT / row["path"]).resolve(strict=True)
            if test_path == train_path:
                arrays_equal = True
            else:
                with np.load(test_path, allow_pickle=False) as left, np.load(train_path, allow_pickle=False) as right:
                    arrays_equal = all(np.array_equal(left[k],right[k]) for k in MOTION_ARRAYS)
            matches[key] = arrays_equal
    return {
        "manifest": str(library),
        "present": len(matches),
        "matching_reference_arrays": sum(matches.values()),
        "present_by_task": {task:sum(clip_name(c) in matches for c in clips if c["task"]==task) for task in TASKS},
        "absent": sorted(set(by_id) - set(matches)),
        "reference_array_differences": sorted(k for k,v in matches.items() if not v),
    }


def stand(meta, checkpoint):
    from deploy.native_actor import NativeMotionController
    from deploy.run_motion import Reference
    from mjlab.scene import Scene
    from press_buttons import controller_config
    from record_native_comparison import nominal_physics
    from training.p4_config import make_env_cfg

    dst = OUT / "static-hold"
    source = next(c for c in read(OLD_EVAL/"tracking/clips.json") if clip_name(c).endswith("/idle_to_idle_right_002__A068.csv"))
    path = dst / "reference.npz"
    old = read(dst/"previous.json")
    with np.load(path,allow_pickle=False) as f, np.load(source["path"],allow_pickle=False) as src:
        for k in MOTION_ARRAYS:
            assert len(f[k]) == 500
            if k in ("joint_vel","root_ang_vel_w","root_lin_vel_w"):
                assert np.count_nonzero(f[k]) == 0
            else:
                assert np.all(f[k] == src[k][0])
    clip = dict(source,frames=500,path=str(path),file=str(path),category="static",split="fixed-held-pose")
    cfg = make_env_cfg(meta["config"],[clip])
    model = Scene(cfg.scene,"cpu").compile()
    nominal_physics(cfg,model)
    config = controller_config(meta,model,[clip])
    ref = Reference(dst,clip,meta["layout"])
    controller = NativeMotionController.from_checkpoint(dst,config,model,checkpoint,meta["config"]["device"])
    ankles = [model.body(f"robot/{s}_ankle_roll_link").id for s in ("left","right")]
    foot_positions = []
    def sample(data, *unused):
        foot_positions.append(data.xpos[ankles].copy())
    result, poses = controller.episode(ref,clip,on_state=sample)
    feet = np.asarray(foot_positions)
    foot_delta = feet - feet[0]
    disp = np.linalg.norm(poses[:,:2]-poses[0,:2],axis=1)
    assert np.array_equal(poses[0,:3], old["initial_pelvis_xyz_m"])
    new = dict(round=32000,steps=result["steps"],termination=result["termination"],
               initial_pelvis_xyz_m=poses[0,:3].tolist(),final_pelvis_xyz_m=poses[-1,:3].tolist(),
               final_pelvis_xy_disp_m=float(disp[-1]),max_pelvis_xy_disp_m=float(disp.max()),
               pelvis_height_min_max_m=[float(poses[:,2].min()),float(poses[:,2].max())],
               feet_max_xy_disp_m=np.linalg.norm(foot_delta[:,:,:2],axis=2).max(axis=0).tolist(),
               feet_max_z_rise_m=foot_delta[:,:,2].max(axis=0).tolist(),
               ankle_body_max_z_m=feet[:,:,2].max(axis=0).tolist(),
               pelvis_xy_first_1s_5s_10s_m=[float(disp[i]) if len(disp)>i else None for i in (50,250,500)],
               parity=controller.parity["max_abs_error"])
    save(dst/"filtered.json",new)
    return old,new


def compare(old_meta, new_meta, clips, before, after):
    old_track=read(OLD_EVAL/"tracking"/ROUND)
    new_track=read(OUT/"tracking"/ROUND)
    old_cond=read(OLD_EVAL/"tracking/conditions.json")
    new_cond=read(OUT/"tracking/conditions.json")
    assert {k:v for k,v in old_cond.items() if k!="rounds"}=={k:v for k,v in new_cond.items() if k!="rounds"}
    assert old_track["context"] == new_track["context"]
    assert [(c["clip_id"],c["frames"]) for c in old_track["clips"]]==[(c["clip_id"],c["frames"]) for c in new_track["clips"]]
    buttons=[]
    for folder in BUTTONS:
        assert read(OLD_EVAL/folder/"fixtures.json") == read(OUT/folder/"fixtures.json")
        previous=read(OLD_EVAL/folder/ROUND)["clips"]
        current=read(OUT/folder/ROUND)["clips"]
        for a,b in zip(previous,current,strict=True):
            assert clip_name(a)==clip_name(b)
            buttons.append(dict(clip_id=clip_name(a),scenario=a["scenario"],previous_success=a["success"],filtered_success=b["success"],
                                previous_trigger=a["trigger"],filtered_trigger=b["trigger"],previous_travel_m=a["max_press_m"],filtered_travel_m=b["max_press_m"]))
    assert len(buttons)==8 and len({x["clip_id"] for x in buttons})==8
    libraries=[(PROJECT / m["config"]["training_list"]).with_name("motions.jsonl") for m in (old_meta,new_meta)]
    groups=dict(previous=old_track["groups"],filtered=new_track["groups"])
    comparison=dict(
        checkpoints=dict(previous=str(OLD_TRAIN/CKPT),filtered=str(NEW_TRAIN/CKPT)),
        tracking_groups=groups,
        macro_mean_normalized_return={t:mean(results[k]["return"] for k in TASKS) for t,results in groups.items()},
        tracking_task_count=dict(Counter(c["task"] for c in clips)),
        physical_buttons=dict(total=len(buttons),previous_success=sum(b["previous_success"] for b in buttons),
                              filtered_success=sum(b["filtered_success"] for b in buttons),
                              previous_triggers=sum(b["previous_trigger"] for b in buttons),filtered_triggers=sum(b["filtered_trigger"] for b in buttons),
                              changed_success=[b["clip_id"] for b in buttons if b["previous_success"]!=b["filtered_success"]],clips=buttons),
        static_pose=dict(source="idle_to_idle_right_002__A068",frame=0,nominal_seconds=10,
                         previous=before,filtered=after),
        training_membership={key:training_members(lib,clips) for key,lib in zip(("previous","filtered"),libraries,strict=True)},
        same_physical_conditions=dict(observation_layout=True,nominal_context=True,tracking_motion_order_and_frames=True,
                                      solver_iterations=new_cond["solver_iterations"],foot_friction=new_cond["foot_friction"],
                                      control_step_s=new_cond["control_step_s"],reference_start=new_cond["reference_start_frame"],
                                      button_geometry_and_conditions=True,identical_static_reference=True),
        scope="同一随机种子的一对训练。48 段指定动作、8 次实体按钮仿真和一种 10 秒恒定姿态。跟踪得分先在组内按片平均，再对四类取等权平均。")
    save(OUT/"comparison.json",comparison)
    return comparison


def main():
    os.environ.setdefault("MUJOCO_GL","egl")
    for path in (PROJECT,OLD_EVAL,PROJECT.parent/"supermimic-main/src",PROJECT.parent/"mjlab_research/src"):
        sys.path.insert(0,str(path))
    import evaluate
    import press_buttons
    import torch
    from training.fs2_capacity import read_checkpoint_metadata
    from training.p4_config import configure_process

    torch.set_num_threads(2)
    checkpoint=NEW_TRAIN/CKPT
    old_meta=read_checkpoint_metadata(OLD_TRAIN/CKPT)
    new_meta=read_checkpoint_metadata(checkpoint)
    assert old_meta["completed_rounds"]==new_meta["completed_rounds"]==32000
    assert old_meta["layout"]==new_meta["layout"]
    for k in ("control_manifest","evaluation_physics","mujoco_solver","robot_xml","seed"):
        assert old_meta["config"][k] == new_meta["config"][k],k
    for k in ("sim","actions","decimation","events","observations","rewards","terminations"):
        assert old_meta["env"][k] == new_meta["env"][k],k
    clips = read(OLD_EVAL/"tracking/clips.json")
    assert len(clips)==48 and all(Path(r["path"]).is_file() for r in clips)
    evaluate.TRAIN=press_buttons.TRAIN=NEW_TRAIN
    evaluate.OUTPUT=press_buttons.OUTPUT=OUT
    evaluate.choose_clips=lambda joint_names: clips
    with tempfile.TemporaryDirectory(prefix="filtered-32k-eval-runtime-") as folder:
        cache=Path(folder)
        evaluate.configure_process=lambda dst,**kwargs:configure_process(dst,warp_cache=cache/"warp",compiler_cache=cache)
        evaluate.evaluate([32000],OUT/"tracking")
        for name in BUTTONS:
            press_buttons.evaluate([32000],OUT/name,mirrored=name.endswith("mirrored"))
        old,new=stand(new_meta,checkpoint)
        comparison=compare(old_meta,new_meta,clips,old,new)
    print("comparison",comparison["macro_mean_normalized_return"],comparison["physical_buttons"]["previous_success"],comparison["physical_buttons"]["filtered_success"],flush=True)


if __name__=="__main__":
    main()
