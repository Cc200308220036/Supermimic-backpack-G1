from pathlib import Path
from collections import Counter
from hashlib import file_digest
import json, math
def read(p): return json.loads(Path(p).read_text())
def sha(p):
 with Path(p).open('rb') as f: return file_digest(f,'sha256').hexdigest()
manifest=read('configs/data/bones_seed_subset_manifest.json')
protocol_path='configs/eval/p5_tracking.json'
protocol=read(protocol_path)
contract=read('configs/robot/g1_backpack_control_contract.json')
listed={s:Path(f'configs/data/bones_seed_{s}.txt').read_text().splitlines() for s in ('train','validation')}
groups={s:{x['source_group'] for x in manifest['clips'] if x.get('split')==s} for s in listed}
assert groups['train'].isdisjoint(groups['validation'])
clips={}
for split, paths in listed.items():
 for p in paths:
  clip,= [x for x in manifest['clips'] if x.get('split')==split and p.endswith('/'+x['npz'])]
  assert sha(p)==clip['npz_sha256']
  clips[clip['clip_id']]=(split,clip['category'],clip['frames'])
roots={k:Path('runs')/v for k,v in {'capacity':'p5-capacity-20261125','single':'p5-single-20261125','multi':'p5-multi-20261125-r3','refine':'p5-multi-refine-20261125'}.items()}
ck_src=roots['multi']/'checkpoints/iter-004096'
assert all((roots[k]/'configuration.json').stat().st_mtime>Path(protocol_path).stat().st_mtime for k in roots)
out={'training':{},'checkpoints':{},'reports':{},'versions':{},'protocol_sha256':sha(protocol_path),'verified_npz':len(clips)}
for kind,d in roots.items():
 cfg=read(d/'configuration.json')
 assert (kind=='capacity' or cfg['evaluation_protocol']==protocol) and cfg['task_id']=='SuperMimic-GenCoord-G1-Backpack'
 assert cfg.get('initial_checkpoint')==(str(ck_src.resolve()) if kind=='refine' else None)
 if kind=='refine': assert all(v['max_abs_error']<=1e-6 for v in cfg['initial_fixed_outputs'].values())
 assert cfg['config']['robot_xml'].endswith('g1_backpack_mjlab/xmls/g1.xml')
 for p,h in cfg['inputs']['files'].items(): assert sha(p)==h
 initial=read(d/'checkpoints/iter-000000/configuration.json')
 assert initial['parameters_still_initial'] and not any(initial['optimizer_steps'].values())
 paths=[str(Path(p).resolve()) for p in (listed['train'][:1] if kind in ('capacity','single') else listed['train'])]
 assert (d/'motions.txt').read_text().splitlines()==paths==[x['path'] for x in cfg['inputs']['clips']]
 assert not set(paths).intersection(str(Path(p).resolve()) for p in listed['validation'])
 layout=cfg['layout']; assert layout['joint_names']==[x['joint_name'] for x in contract['joints']]
 assert len(layout['joint_names'])==29 and layout['history_length']==10 and layout['physics_dt_s']==0.005 and layout['policy_dt_s']==0.02
 assert cfg['runner']['representation']=='gencoord' and cfg['runner']['actor_obs']=='proprio'
 assert len(layout['tracked_bodies'])==14 and layout['goal_reference_frames']==10 and layout['goal_reference_stride']==5
 train=[json.loads(line) for line in (d/'training.jsonl').open()]
 assert [t['iteration'] for t in train]==list(range(len(train)))
 updates=[u for t in train for u in t['learning']]
 counts=updates[-1]['optimizer_steps']
 summary=read(d/'summary.json')
 assert sum(t['env_transitions'] for t in train)==summary['env_transitions']
 assert dict(counts)==summary['optimizer_steps'] and len(updates)==summary['updates']
 assert set(summary['clip_transitions'])=={x['clip_id'] for x in cfg['inputs']['clips']}
 assert all(summary['clip_transitions'].values())
 out['training'][kind]={'transitions':summary['env_transitions'],'optimizer_steps':dict(counts),'source':cfg.get('initial_checkpoint'),'training_clips':len(paths)}
 out['versions']=cfg['versions']['upstream']
 for c in (d/'checkpoints').glob('iter-*'):
  files=read(c/'files.json')
  assert set(files)=={'actor.pt','critic.pt','configuration.json','fixed_io.pt','world_model.pt'}
  for f,r in files.items(): assert (c/f).stat().st_size==r['bytes'] and sha(c/f)==r['sha256']
  m=read(c/'configuration.json'); prefix=[u for t in train[:m['iteration']+1] for u in t['learning']]
  ct=prefix[-1]['optimizer_steps'] if prefix else {k:0 for k in m['optimizer_steps']}
  assert len(prefix)==m['updates'] and {key:ct[key] for key in m['optimizer_steps']}==m['optimizer_steps']
  assert sum(t['env_transitions'] for t in train[:m['iteration']+1])==m['env_transitions']
  out['checkpoints'][str(c)]={'actor_sha256':files['actor.pt']['sha256'],'updates':m['optimizer_steps'],'verified_files':len(files)}
for kind in ('single','multi','refine'):
 for report in sorted(roots[kind].glob('evaluation-p5-*/report.json')):
  data=read(report); d=report.parent; rows=data['episodes']; totals={}; failures=[]
  assert len({r['clip_id'] for r in rows})==len(rows)
  if d.name.endswith('-full'): assert {r['clip_id'] for r in rows}==set(clips)
  for row in rows:
   name=row['clip_id']; split,category,frames=clips[name]
   assert (row['split'],row['category'],row['frames'])==(split,category,frames)
   item=read(d/'episodes'/f'{name}.json')
   ep=item['rollout']; rec=ep['records']; last=rec[-1]; flags=last['termination_terms']
   assert flags==ep['termination_terms'] and ep['step_count']==row['steps']==len(rec)
   assert last['after_reset_initial_state'] is not None
   assert all(r['after_reset_initial_state'] is None for r in rec[:-1])
   start=ep['start_frame']
   for i,r in enumerate(rec):
    assert r['reference_before']==start+i and r['scored_reference_local_frame']==min(i+1,frames-1)
    assert len(r['raw_action'])==len(r['joint_pos_target'])==29
   completed=(len(rec)==frames and row['last_reference_frame']==frames-1 and flags['motion_end'] and not any(x for k,x in flags.items() if k!='motion_end'))
   assert completed==row['complete']
   assert math.isclose(sum(r['pelvis_position_error_m'] for r in rec)/len(rec),row['pelvis_mean_m'],abs_tol=1e-8)
   assert math.isclose(sum(r['joint_mae_rad'] for r in rec)/len(rec),row['joint_mae_rad'],abs_tol=1e-8)
   key=split+'/'+category
   group=totals.setdefault(key,[0,0]); group[0]+=completed; group[1]+=1
   if not completed: failures.append({k:row[k] for k in ('clip_id','steps','seconds','termination')})
  pilot=next((r for r in rows if r['clip_id']==protocol['first_walk']),None)
  env=read(d/'environment.json'); assert env['payload_kg']==4.1 and env['step_dt_s']==.02
  reload=read(d/'reload.json'); assert all(x['max_abs_error']<=1e-6 for x in reload['fixed_outputs'].values())
  record={'totals':totals,'failures':failures,'pilot':pilot,'reload_pid':reload['process_id']}
  if pilot:
   item=read(d/'episodes'/f"{pilot['clip_id']}.json")['metrics']
   record['pilot_contact']={k:item[k] for k in ('foot_ground_contact_steps','foot_horizontal_slide_m_s','backpack_contact_steps')}
   record['pilot_max_joint_saturation_fraction']=max(j['saturation_fraction'] for j in item['joints'].values())
  out['reports'][str(report)]=record
selected=[v for k,v in out['reports'].items() if 'refine' in k and '002048-full' in k]
assert len(selected)==2 and len({x['reload_pid'] for x in selected})==2
for x in selected:
 p=x['pilot']; assert p['complete'] and p['pelvis_mean_m']<=.2 and p['joint_mae_rad']<=.35
 assert sum(v[0] for k,v in x['totals'].items() if k.startswith('train/'))>=30
 assert sum(v[0] for k,v in x['totals'].items() if k.startswith('validation/'))>=8
print(json.dumps(out,indent=2))
