"""核对最新接续模型在原生 MuJoCo 中的参考动作跟踪。"""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

WORK = Path('/home/jeir/cyw/SuperMimic_ws/G1_work')
RUN = WORK / 'runs/bones-seed-backpack-ground-2cm-32000'
EXPERIMENT = RUN / 'official-velocity-from-080000-proprio10'
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(WORK))
sys.path.insert(0, str(EXPERIMENT / 'gait-comparison/four-speed-mujoco-20261202'))
from run_comparison import scene
import mujoco
import numpy as np
import torch
from deploy.run_motion import Reference, rotation
from supermimic.representations import GenCoordRepresentation
from supermimic.runners.run_config import load_runner_cfg
from supermimic.runners.supermimic_runner import build_actor
from supermimic.tasks.task_spec import build_actor_obs_td
from evaluation.official_velocity_checkpoints import evaluation_config


def save(name, payload):
    (OUT / name).write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def setup():
    torch.set_num_threads(2)
    point, = (EXPERIMENT / 'navigation-mixed-50000').glob('logs/*/*/checkpoints/step-050000')
    meta = json.loads((point / 'metadata.json').read_text())
    model, controller, _ = scene()
    cfg = load_runner_cfg({'runner_cfg': meta['runner']})
    assert cfg.actor_obs == 'proprio' and cfg.history_length == 10
    rep = GenCoordRepresentation(model.nu, torch.tensor(controller.offset))
    wm = SimpleNamespace(representation=rep, num_actions=model.nu, num_goals=controller.layout['env_goal_dim'])
    actor = build_actor(cfg, wm, 'cpu').eval()
    weights = torch.load(point / 'actor.pt', map_location='cpu', weights_only=True)
    actor.load_state_dict(weights, strict=True)
    actor.set_slot_mix({'motion': 1.0, 'velocity': 0.0})

    @torch.inference_mode()
    def action(history, goal):
        return actor(build_actor_obs_td({'motion': torch.from_numpy(goal[None])},
                                       torch.from_numpy(history[None])))[0].numpy()

    controller.action = action
    envcfg = evaluation_config(RUN / 'evaluation/static-hold/reference.npz')
    controller.config['termination'] = {
        name: envcfg.terminations[name].params['threshold'] for name in ('anchor_pos', 'anchor_ori')}
    controller.config['protocol']['protocol'] = 'native-motion-reference-review'
    clips_path = RUN / 'official-48-motion-comparison/conditions.json'
    clips_path = Path(json.loads(clips_path.read_text())['clips'])
    clips = json.loads(clips_path.read_text())
    for clip in clips:
        clip['file'] = clip['path']
        clip.setdefault('split', 'unspecified')
        clip.setdefault('category', clip['task'])
    return point, model, controller, rep, clips, weights, meta


def main():
    point, model, c, rep, clips, weights, meta = setup()
    parent = torch.load(Path(meta['initialize_from']) / 'actor.pt', map_location='cpu', weights_only=True)
    comparison = {}
    for group in ('encoders.motion.', 'decoder.', 'obs_normalizer.', 'goal_normalizers.motion.', 'encoders.velocity.'):
        keys = [k for k in weights if k.startswith(group)]
        changed = [k for k in keys if not torch.equal(weights[k], parent[k])]
        comparison[group] = {'tensors': len(keys), 'changed': len(changed)}
    report = {'checkpoint': str(point), 'initial_steps': meta['initial_step'],
              'continuation_steps': meta['continuation_steps'], 'parameter_comparison': comparison,
              'physics': 'native MuJoCo', 'mujoco_version': mujoco.__version__, 'inference': 'PyTorch CPU',
              'dt_s': c.layout['policy_dt_s'], 'physics_dt_s': model.opt.timestep,
              'solver_iterations': model.opt.iterations, 'solver_ls_iterations': model.opt.ls_iterations,
              'termination': c.config['termination'], 'cases': []}
    (OUT / 'trajectories').mkdir(exist_ok=True)
    if (OUT / 'report.json').exists():
        previous = json.loads((OUT / 'report.json').read_text())
        assert previous['checkpoint'] == str(point)
        report['cases'] = previous['cases']
        report['goal_comparison_max_abs'] = previous['goal_comparison_max_abs']
    for i, clip in enumerate(clips):
        if i < len(report['cases']):
            continue
        reference = Reference(WORK, clip, c.layout)
        assert reference.pose.shape == (clip['frames'], model.nq)
        c.config['protocol']['episode_limit_s'] = (clip['frames'] + 1) * c.layout['policy_dt_s']
        if i == 0:
            with np.load(clip['file']) as values:
                motion = SimpleNamespace(**{k: torch.tensor(values[k], dtype=torch.float32) for k in
                    ('root_pos_w', 'root_quat_w', 'joint_pos', 'joint_vel')},
                    motion_ends=torch.tensor([clip['frames']]))
            times = [0, clip['frames']//2, clip['frames']-1]
            errors = []
            with torch.inference_mode():
                for t in times:
                    aux = torch.tensor(reference.pose[t:t+1,:7], dtype=torch.float32)
                    _, goal = rep.compute_wm_goal(motion, torch.tensor([t]), aux)
                    native = reference.goal(t, rotation(reference.pose[t,3:7]))
                    np.testing.assert_allclose(native, goal[0].numpy(), atol=2e-6, rtol=1e-5)
                    errors.append(float(np.max(np.abs(native-goal[0].numpy()))))
            report['goal_comparison_max_abs'] = max(errors)
        result, poses = c.episode(reference, clip)
        result.update(task=clip['task'], source=clip['path'], index=i)
        report['cases'].append(result)
        np.savez_compressed(OUT / 'trajectories' / f'{i:02d}.npz', qpos=poses)
        save('report.json', report)
        print(i+1, clip['task'], result['complete'], result['steps'],
              round(result['joint_mae_rad'], 4), round(result['pelvis_mean_m'],4), flush=True)
    report['groups'] = {}
    for task in ('walk', 'run', 'weight_shift', 'button'):
        rows = [r for r in report['cases'] if r['task'] == task]
        report['groups'][task] = {'complete': sum(r['complete'] for r in rows), 'total': len(rows),
            **{key: float(np.mean([r[key] for r in rows])) for key in
               ('joint_mae_rad', 'pelvis_mean_m', 'pelvis_horizontal_final_m')}}
    report['complete'] = True
    save('report.json', report)
    print(json.dumps(report['groups'], ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
