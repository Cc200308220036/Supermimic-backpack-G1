"""核对新增自然慢走的采样覆盖，并复用现有背包模型作短时动作跟踪。"""
import json
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

OUT = Path(__file__).resolve().parent
WORK = OUT.parents[1]
OLD = Path('/home/jeir/cyw/SuperMimic_ws')
EXPERIMENT = OLD / 'G1_work/runs/bones-seed-backpack-ground-2cm-32000/official-velocity-from-080000-proprio10'
ANALYSIS = EXPERIMENT / 'analysis-20261203-start-heading'
DATA = WORK / 'data/velocity-distillation-expanded'
NORMAL = WORK / 'data/normal-forward-walk'


def write(name, obj):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def coverage():
    clips = json.loads((NORMAL / 'selection.json').read_text())['clips']
    names = json.loads((DATA / 'packed/motion_names.json').read_text())
    grouped = defaultdict(list)
    for name in names:
        source, span = name.rsplit('@', 1)
        start, end = map(int, span.split('-'))
        grouped[source].append((start, end))
    rows = []
    for clip in clips:
        lo, hi = map(int, np.rint(np.array(clip['source_time_s']) * 50))
        source = ('lafan1/g1/' + clip['source_id']) if clip['data_source'] == 'LAFAN1' else clip['source_id']
        covered, starts = set(), set()
        for a, b in grouped[source]:
            covered.update(range(max(a, lo), min(b, hi)))
            starts.update(f for f in range(a + 4, b - 77, 5) if lo + 4 <= f and f + 77 < hi)
        rows.append(dict(clip_id=clip['clip_id'], source=source, phase=clip['phase'],
                         mean_forward=clip['forward_m_s'], frames=hi-lo,
                         covered_frames=len(covered), matcher_starts_with_full_natural_future=len(starts)))
    added = [json.loads(line) for line in (DATA / 'added-motions.jsonl').open()]
    lafan = [r for r in added if r['dataset'] == 'LAFAN1']
    result = dict(natural_clips=rows, lafan_added_windows=len(lafan),
                  lafan_window_frames=[r['frames'] for r in lafan],
                  lafan_matcher_starts_before_holdout=sum(len(range(4, r['frames']-77, 5)) for r in lafan),
                  lafan_windows_without_matcher_starts=sum(r['frames'] <= 81 for r in lafan),
                  natural_total_frames=sum(r['frames'] for r in rows if r['phase']=='持续前行'),
                  natural_covered_frames=sum(r['covered_frames'] for r in rows if r['phase']=='持续前行'),
                  natural_matcher_starts=sum(r['matcher_starts_with_full_natural_future'] for r in rows if r['phase']=='持续前行'))
    write('sampling-coverage.json', result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('natural_clips','lafan_window_frames')},ensure_ascii=False),flush=True)


def tracking():
    sys.path[:0] = [str(OLD / 'official-upstream/supermimic/src'), str(OLD / 'official-upstream/mjlab_research/src'), str(ANALYSIS)]
    import torch
    import mujoco
    from analyze_assets import gait
    from replay_cruise import weights
    from summarize_detail import geometry
    from supermimic.representations import GenCoordRepresentation, _assemble_goal
    from supermimic.runners.run_config import load_runner_cfg
    from supermimic.runners.supermimic_runner import build_actor
    from supermimic.tasks.task_spec import build_actor_obs_td
    import supermimic.models

    torch.set_num_threads(1)
    model, controller, _ = gait.scene()
    checkpoint = weights()['mixed40000']
    cfg = load_runner_cfg({'runner_cfg': json.loads((checkpoint / 'metadata.json').read_text())['runner']})
    wm = SimpleNamespace(representation=GenCoordRepresentation(model.nu, torch.tensor(controller.offset)),
                         num_actions=model.nu, num_goals=controller.layout['env_goal_dim'])
    actor = build_actor(cfg, wm, 'cpu').eval()
    actor.load_state_dict(torch.load(checkpoint / 'actor.pt', map_location='cpu', weights_only=True), strict=True)
    actor.set_slot_mix({'motion': 1.0})
    cases = [('clips/lafan_walk3_subject1_00204_00309.npz', 100),
             ('clips/lafan_walk2_subject4_02703_02892.npz', 100),
             ('clips/lafan_walk3_subject4_00426_00600.npz', 100),
             ('transitions/lafan_walk3_subject1_00135_00195.npz', 50)]
    rows, saved = [], {}
    tensor = lambda x: torch.tensor(x, dtype=torch.float32)
    torso = model.body('robot/torso_link').id
    with torch.inference_mode():
        for path, steps in cases:
            with np.load(NORMAL / path) as z:
                arrays = {k: z[k] for k in ('root_pos_w', 'root_quat_w', 'root_lin_vel_w', 'root_ang_vel_w', 'joint_pos', 'joint_vel')}
            d = gait.load_start(model, controller, arrays, 0, True)
            history = np.tile(controller.sensor(d, gait.rotation(d.qpos[3:7]), np.zeros(29)), (10, 1))
            poses, velocities, tilts = [d.qpos.copy()], [], []
            for i in range(steps):
                idx = i + np.arange(10) * 5
                assert idx[-1] < len(arrays['joint_pos'])
                content = np.concatenate([arrays['joint_pos'][idx], arrays['joint_vel'][idx]], axis=-1).reshape(1, -1)
                _, goal = _assemble_goal(tensor(content), tensor(d.qpos[None, :3]), tensor(d.qpos[None, 3:7]),
                                        tensor(arrays['root_pos_w'][idx][None]), tensor(arrays['root_quat_w'][idx][None]))
                action = actor(build_actor_obs_td({'motion': goal}, tensor(history[None]))).numpy()[0]
                d.ctrl[controller.ctrl] = controller.offset + controller.scale * action
                mujoco.mj_step(model, d, nstep=4)
                mujoco.mj_forward(model, d)
                history[:-1] = history[1:]
                history[-1] = controller.sensor(d, gait.rotation(d.qpos[3:7]), action)
                rot = gait.rotation(d.qpos[3:7])
                heading = rot[:2, 0] / np.linalg.norm(rot[:2, 0])
                velocities.append(float(heading @ d.qvel[:2]))
                poses.append(d.qpos.copy())
                tilts.append(float(np.degrees(np.arccos(np.clip(d.xmat[torso, 8], -1, 1)))))
            actual = np.asarray(poses)
            reference = np.concatenate([arrays['root_pos_w'][:steps+1], arrays['root_quat_w'][:steps+1], arrays['joint_pos'][:steps+1]], axis=1)
            arm, _, _ = geometry(model, actual)
            reference_arm, _, _ = geometry(model, reference)
            error = np.degrees(actual[1:, controller.qpos[15:]] - reference[1:, controller.qpos[15:]])
            qw, qx, qy, qz = arrays['root_quat_w'][:steps].T
            yaw = np.arctan2(2*(qw*qz+qx*qy), 1-2*(qy*qy+qz*qz))
            linear = arrays['root_lin_vel_w'][:steps]
            target = np.cos(yaw)*linear[:, 0] + np.sin(yaw)*linear[:, 1]
            row = dict(clip=path, duration_s=steps*.02, reference_mean_vx=float(target.mean()),
                       actual_mean_vx=float(np.mean(velocities)), arm_joint_rms_deg=float(np.sqrt(np.mean(error**2))),
                       elbow_bend_mae_deg=float(np.abs(arm[1:, [0, 5]]-reference_arm[1:, [0, 5]]).mean()),
                       min_root_height=float(actual[:, 2].min()), max_torso_tilt_deg=max(tilts),
                       fell=bool(actual[:, 2].min()<.48 or max(tilts)>45 or not np.isfinite(actual).all()))
            rows.append(row)
            saved[Path(path).stem+'_actual'] = actual
            saved[Path(path).stem+'_reference'] = reference
            print(json.dumps(row,ensure_ascii=False),flush=True)
    write('lafan-motion-tracking.json', dict(checkpoint=str(checkpoint), source_module=supermimic.models.__file__,
                                           control_dt=.02, input='完整动作示范及十帧本体',
                                           start='示范首帧姿态和速度，首帧本体复制十份', cases=rows))
    np.savez_compressed(OUT / 'lafan-motion-tracking.npz', **saved)


def render():
    import subprocess
    sys.path[:0] = [str(OLD / 'official-upstream/supermimic/src'), str(OLD / 'official-upstream/mjlab_research/src'), str(ANALYSIS)]
    from PIL import Image, ImageDraw
    from render_detail import View, gait, record
    import mujoco

    results = json.loads((OUT / 'lafan-motion-tracking.json').read_text())
    arrays = np.load(OUT / 'lafan-motion-tracking.npz')
    model, _, _ = gait.scene()
    view = View(model)
    reference_tilts = []
    try:
        for row in results['cases']:
            name = Path(row['clip']).stem
            poses = [arrays[name+'_reference'], arrays[name+'_actual']]
            duration = len(poses[0])-1
            def frame(k):
                img = Image.new('RGB', (960, 1040), '#14242d')
                draw = ImageDraw.Draw(img)
                draw.text((12, 8), name, font=record.font(20, True), fill='white')
                draw.text((12, 36), f'动作输入跟踪  t={k*.02:.2f}s  参考均速 {row["reference_mean_vx"]:.3f}  实速 {row["actual_mean_vx"]:.3f} m/s', font=record.font(18), fill='white')
                for j, (label, q) in enumerate(zip(('原始示范', '4万轮动作分支'), poses)):
                    y = 80+j*475
                    draw.text((12, y), label+' 正面 / 侧面', font=record.font(20, True), fill='white')
                    img.paste(view.frame(q[k], True), (0, y+35))
                    img.paste(view.frame(q[k], False), (480, y+35))
                return img
            sheet = Image.new('RGB', (1920, 520))
            for j, k in enumerate(np.rint(np.linspace(0, duration, 4)).astype(int)):
                sheet.paste(frame(k).resize((480, 520)), (j*480, 0))
            sheet.save(OUT / (name+'-tracking.jpg'))
            if name == 'lafan_walk3_subject1_00204_00309':
                process = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '960x1040', '-r', '25', '-i', '-', '-an', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18', '-threads', '2', '-pix_fmt', 'yuv420p', str(OUT / (name+'-half-speed.mp4'))], stdin=subprocess.PIPE)
                for k in range(duration+1):
                    process.stdin.write(frame(k).tobytes())
                process.stdin.close()
                assert process.wait() == 0
            d = mujoco.MjData(model)
            angles = []
            for q in poses[0]:
                d.qpos[:] = q
                mujoco.mj_forward(model, d)
                angles.append(float(np.degrees(np.arccos(np.clip(d.xmat[model.body('robot/torso_link').id, 8], -1, 1)))))
            reference_tilts.append(dict(clip=row['clip'], max_reference_torso_tilt_deg=max(angles)))
    finally:
        view.renderer.close()
        arrays.close()
    write('reference-tilts.json', reference_tilts)


if __name__ == '__main__':
    coverage()
    tracking()
    render()
