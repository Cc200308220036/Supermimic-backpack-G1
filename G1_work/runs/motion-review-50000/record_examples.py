"""用已保存的物理轨迹录制实测机器人和参考姿态。"""
from contextlib import ExitStack
import json
import numpy as np
from evaluate_native import OUT, WORK, setup
from deploy.record_native_overlay import Overlay
from deploy.run_motion import Reference
import mujoco


def main():
    _, model, controller, _, clips, _, _ = setup()
    report = json.loads((OUT / 'report.json').read_text())
    assert report['complete']
    selected = []
    labels = {'walk': '行走', 'run': '跑步', 'weight_shift': '重心转移', 'button': '按键动作'}
    for task in labels:
        cases = sorted([r for r in report['cases'] if r['task'] == task], key=lambda r:r['joint_mae_rad'])
        selected.append((labels[task], cases[len(cases)//2]))
    worst = max(report['cases'], key=lambda r:r['pelvis_mean_m'])
    if worst['index'] not in [row['index'] for _,row in selected]:
        selected.append(('位置偏差最大片段', worst))
    videos = []
    for label, row in selected:
        i = row['index']
        clip = clips[i]
        reference = Reference(WORK, clip, controller.layout)
        with np.load(OUT / 'trajectories' / f'{i:02d}.npz') as saved:
            poses = saved['qpos']
        path = OUT / f'{i:02d}-{row["task"]}.mp4'
        data = mujoco.MjData(model)
        with ExitStack() as stack:
            video = Overlay(model, reference, path, f'接续 5 万轮 · {label}', controller.layout,
                            stack, size=(1280, 720), follow=True)
            for step, pose in enumerate(poses):
                if step % 2 and step != len(poses)-1:
                    continue
                data.qpos[:] = pose
                mujoco.mj_forward(model, data)
                video.capture(data, step, min(step, clip['frames']-1), None,
                              {'end': step == len(poses)-1})
                if step == (len(poses)//4)*2:
                    from PIL import Image
                    Image.fromarray(video.renderer.render()).save(OUT / f'{i:02d}-{row["task"]}.png')
        videos.append({'label': label, 'case_index': i, 'file': str(path),
                       'joint_mae_rad': row['joint_mae_rad'], 'pelvis_mean_m': row['pelvis_mean_m']})
        print(path.name, flush=True)
    (OUT / 'videos.json').write_text(json.dumps(videos, ensure_ascii=False, indent=2)+'\n')


if __name__ == '__main__':
    main()
