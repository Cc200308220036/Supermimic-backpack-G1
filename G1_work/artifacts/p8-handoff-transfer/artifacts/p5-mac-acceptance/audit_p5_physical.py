import json, torch
from pathlib import Path
from math import isclose
roots=['p5-single-20261125','p5-multi-20261125-r3','p5-multi-refine-20261125']
out={'training_exposure':{},'replay':{}}
for run in roots:
 root=Path('runs')/run
 cfg=json.loads((root/'configuration.json').read_text())
 path=root/'physical-transitions.pt'
 saved=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
 ref=saved['pre_step_reference_by_iteration_and_env']
 clips=cfg['inputs']['clips']
 boundaries=torch.tensor([c['end'] for c in clips], dtype=ref.dtype)
 labels=torch.searchsorted(boundaries,ref.contiguous(),right=True)
 assert int(labels.max()) < len(clips)
 counts=torch.bincount(labels.flatten(),minlength=len(clips))
 actual=dict(zip([c['clip_id'] for c in clips],counts.tolist(),strict=True))
 summary=json.loads((root/'summary.json').read_text())
 assert summary['clip_transitions']==actual and ref.numel()==summary['env_transitions']
 out['training_exposure'][run]={'record_shape':list(ref.shape),'counts':actual}
layout=cfg['layout']
offset=layout['action_offset']; scale=layout['action_scale']
for d in sorted(root.glob('evaluation-p5-*002048-full')):
 env=json.loads((d/'environment.json').read_text())
 bias=env['physical_context'][-29:]
 maximum=0
 measures={'steps':0,'terminal_poses_distinct_from_reset':0,'backpack_contact_episodes':0,'saturation_episodes':0}
 for p in (d/'episodes').glob('*.json'):
  ep=json.loads(p.read_text()); rec=ep['rollout']['records']
  for r in rec:
   err=max(abs(t-(a*s+o-b)) for t,a,s,o,b in zip(r['joint_pos_target'],r['raw_action'],scale,offset,bias,strict=True))
   assert err < 2e-6
   maximum=max(maximum,err)
  end=rec[-1]
  measures['steps']+=len(rec)
  measures['terminal_poses_distinct_from_reset']+=not isclose(end['after_qpos'][2],end['after_reset_initial_state'][2],abs_tol=1e-6)
  measures['backpack_contact_episodes']+=bool(ep['metrics']['backpack_contact_steps'])
  measures['saturation_episodes']+=any(j['saturation_fraction'] for j in ep['metrics']['joints'].values())
 measures['max_actuator_target_formula_error_rad']=maximum
 out['replay'][str(d)]=measures
print(json.dumps(out,indent=2))
