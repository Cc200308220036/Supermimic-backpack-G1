"""Record FS0 host and historical inputs, verify the ledgers, and publish the report."""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from data_tools.fs0_inventory import LONG_SECONDS, META_FIELDS, durations, read_lines

DATA = 'configs/data/bones_seed_fs0_v1.json'
EVAL = 'configs/eval/bones_seed_fs0_v1.json'
PROFILE = 'configs/data/bones_seed_g1.json'
P3 = 'docs/stages/P3_bones_dataset.md'
P0 = 'configs/baseline/project_baseline.json'
P8 = 'configs/baseline/p8_file_manifest.json'
ACTOR_EXPECTED = '409411bece92c6bee7786b36a16160df5e4797687df2b53376689c38188a460d'
REQUEST_METADATA_EXPECTED = '71d09422034946d78f938e9e2ff1e7b68f01c51c7f1099581e9a46b7c87e1dec106d8a'
RUN_CHECKPOINT = 'runs/p5-multi-refine-20261125/checkpoints/iter-002048'
FILES = {'actor.pt', 'critic.pt', 'world_model.pt', 'fixed_io.pt', 'configuration.json'}
GIB = 1024 ** 3
TZ = ZoneInfo('Asia/Shanghai')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def now():
    return datetime.now(TZ).isoformat(timespec='seconds')


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def file_record(path):
    path = Path(path)
    try:
        return dict(path=str(path), bytes=path.stat().st_size, sha256=digest(path))
    except FileNotFoundError:
        return dict(path=str(path), missing=True)


def matches(record, expected):
    return all(record.get(key) == expected[key] for key in ('bytes', 'sha256'))


def command(*args):
    result = subprocess.run(args, capture_output=True, text=True, check=False)
    return dict(exit_code=result.returncode, stdout=result.stdout.strip(), stderr=result.stderr.strip())


def resources():
    start = now()
    mem = {}
    for line in Path('/proc/meminfo').read_text().splitlines():
        name, value = line.split(':', 1)
        if name in {'MemTotal', 'MemAvailable', 'SwapTotal', 'SwapFree'}:
            mem[name + '_bytes'] = int(value.split()[0]) * 1024
    disk = {}
    for path in (Path('.').resolve(), Path('/tmp')):
        info = os.statvfs(path)
        disk[str(path)] = dict(available_bytes=info.f_bavail * info.f_frsize,
                               total_bytes=info.f_blocks * info.f_frsize, available_inodes=info.f_favail,
                               device=os.stat(path).st_dev)
    gpu_info = command('nvidia-smi', '--query-gpu=index,name,driver_version,memory.total,memory.used,memory.free,utilization.gpu',
                       '--format=csv,noheader,nounits')
    gpu = []
    if gpu_info['exit_code'] == 0:
        for row in gpu_info['stdout'].splitlines():
            index, name, driver, total, used, available, utilization = [v.strip() for v in row.split(',')]
            gpu.append(dict(index=int(index), name=name, driver=driver, total_mib=int(total), used_mib=int(used),
                            free_mib=int(available), utilization_pct=int(utilization)))
    jobs = []
    workspace = str(Path.cwd().parent)
    roles = ('training.train_backpack', 'evaluation.evaluate_', 'deploy.export_motion',
             'data_tools.bones_seed', 'data_tools.fs0_')
    for proc in Path('/proc').iterdir():
        if not proc.name.isdecimal() or int(proc.name) == os.getpid():
            continue
        try:
            comm = (proc / 'comm').read_text().strip()
            if comm not in {'python', 'python3', 'python3.13', 'tar', 'gzip', 'pigz', 'rsync', 'uv', 'hf'}:
                continue
            args = (proc / 'cmdline').read_bytes().decode(errors='replace').split('\0')
            role = next((p for p in roles if any(a.startswith(p) for a in args[1:])), None)
            cwd = os.readlink(proc / 'cwd')
            if role or cwd == workspace or cwd.startswith(workspace + '/'):
                jobs.append(dict(pid=int(proc.name), executable=comm, identified_role=role))
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
    return dict(started_at=start, completed_at=now(), hostname=os.uname().nodename, python=sys.version.split()[0],
                logical_cpus=os.cpu_count(), disk=disk, host_memory=mem, gpu=gpu,
                nvidia_smi=command('nvidia-smi'), nvidia_smi_query=gpu_info,
                related_jobs=sorted(jobs, key=lambda job: job['pid']),
                process_scope='procfs visible relevant executable/module and workspace directory at capture time; GPU process list from nvidia-smi')


def source_and_checkpoint(run, data, historical_paths):
    start = time.monotonic()
    profile = load(PROFILE)
    raw = Path('data/raw/bones_seed') / profile['revision']
    scan = load(run / 'archive_scan.json')
    archive_path = raw / profile['archive']
    archive = dict(path=str(archive_path), bytes=scan['bytes'], sha256=scan['sha256'],
                   current_size_bytes=archive_path.stat().st_size)
    metadata = file_record(raw / profile['metadata'])
    source = {}
    blockers = []
    for kind, record in [('archive', archive), ('metadata', metadata)]:
        expected = dict(bytes=profile[kind + '_bytes'], sha256=profile[kind + '_sha256'])
        p3_documented = all(str(value) in Path(P3).read_text() for value in expected.values())
        p3_manifests = all(matches(record, load(path)['source_files'][kind]) for path in data['split']['history_manifests'])
        ok = p3_documented and p3_manifests and matches(record, expected)
        source[kind] = dict(actual=record, expected_p3=expected, p3_document_agrees=p3_documented,
                            both_historical_manifests_match=p3_manifests, matches_p3=ok)
        if not ok:
            blockers.append('source_' + kind + '_differs_from_p3')
    source['metadata']['expected_in_request'] = REQUEST_METADATA_EXPECTED
    source['metadata']['expected_in_request_length'] = len(REQUEST_METADATA_EXPECTED)
    source['metadata']['matches_request_literal'] = metadata.get('sha256') == REQUEST_METADATA_EXPECTED
    if not source['metadata']['matches_request_literal']:
        blockers.append('request_metadata_value_conflicts_with_p3')

    root = Path(RUN_CHECKPOINT)
    files_record = file_record(root / 'files.json')
    expected_files = {} if files_record.get('missing') else load(root / 'files.json')
    checkpoint_files = {}
    safe_names = {name for name in expected_files if Path(name).name == name and name not in {'.', '..'}}
    for name in sorted(safe_names | FILES):
        record = file_record(root / name)
        expected = expected_files.get(name)
        checkpoint_files[name] = dict(actual=record, expected=expected, verified=bool(expected and matches(record, expected)))
    actor_ok = checkpoint_files['actor.pt']['actual'].get('sha256') == ACTOR_EXPECTED
    checkpoint_ok = (set(expected_files) == FILES and actor_ok
                     and all(entry['verified'] for entry in checkpoint_files.values()))
    if not checkpoint_ok:
        blockers.append('p5_checkpoint_verification_failed')
    config_path = root / 'configuration.json'
    config = load(config_path) if config_path.is_file() else {}
    p8_expected = {row['path']: row for row in load(P8)['files']}
    pinned_inputs = config.get('inputs', {}).get('files', {})
    pinned_inputs_ok = {path: file_record(path).get('sha256') == value for path, value in pinned_inputs.items()}
    checked_historical = {}
    for path in sorted(historical_paths):
        actual = file_record(path)
        expected = p8_expected.get(path)
        verified = matches(actual, expected) if expected else None
        checked_historical[path] = dict(actual=actual, p8_expected=expected, p8_match=verified)
        if actual.get('missing') or verified is False:
            blockers.append('historical_input_verification_failed:' + path)
    if len(pinned_inputs_ok) != 4 or not all(pinned_inputs_ok.values()):
        blockers.append('p5_checkpoint_pinned_inputs_differ')

    control = load(data['robot_control_reference'])
    robot_xml = Path(data['robot_xml'])
    xml = file_record(robot_xml)
    payload = control['payload']
    xml_model = ET.parse(robot_xml) if robot_xml.is_file() else None
    inertial = xml_model.find(f".//body[@name='{payload['body'].split('/')[-1]}']/inertial") if xml_model else None
    xml_mass = float(inertial.get('mass')) if inertial is not None else None
    names = [row['joint_name'] for row in control['joints']]
    settings = dict(payload_kg=payload['mass_kg'], xml_payload_kg=xml_mass, joints=len(names),
                    physics_step_s=control['physics_dt_s'], control_step_s=control['policy_dt_s'],
                    physics_substeps=control['decimation'], control_hz=1 / control['policy_dt_s'],
                    joint_names=names, gravity_m_s2=control['gravity_m_s2'])
    cfg_layout = config.get('layout', {})
    robot_ok = (xml.get('sha256') == control['asset']['xml_sha256'] and len(names) == 29
                and settings['payload_kg'] == xml_mass == 4.1 and config.get('iteration') == 2048
                and cfg_layout.get('joint_names') == names
                and [control[key] for key in ('physics_dt_s', 'policy_dt_s', 'decimation')]
                == [cfg_layout.get(key) for key in ('physics_dt_s', 'policy_dt_s', 'decimation')]
                == [0.005, 0.02, 4])
    if not robot_ok:
        blockers.append('robot_or_control_verification_failed')

    upstream = {}
    p0 = load(P0)['upstream']
    for key, repo in [('supermimic', '../supermimic-main'), ('mjlab_research', '../mjlab_research')]:
        git = ('git', '--no-optional-locks', '-C', repo)
        commit = command(*git, 'rev-parse', 'HEAD')
        status = command(*git, 'status', '--porcelain=v1', '--untracked-files=all')
        ok = commit['exit_code'] == 0 and commit['stdout'] == p0[key]['commit'] and status['exit_code'] == 0 and not status['stdout']
        upstream[key] = dict(path=repo, commit=commit, expected_commit=p0[key]['commit'], worktree=status, verified=ok)
        if not ok:
            blockers.append('upstream_revision_or_worktree:' + key)

    return dict(source=source, checkpoint=dict(path=RUN_CHECKPOINT, iteration=config.get('iteration'),
                                             files_manifest=files_record, files=checkpoint_files,
                                             expected_actor=ACTOR_EXPECTED, verified=checkpoint_ok,
                                             pinned_input_matches=pinned_inputs_ok,
                                             replay_sim_context=config.get('layout', {}).get('sim_context')),
                robot=dict(xml=xml, control=checked_historical[data['robot_control_reference']],
                           settings=settings, verified=robot_ok), upstream=upstream,
                historical_inputs=checked_historical, issues=blockers,
                checked_at=now(), elapsed_s=time.monotonic() - start)


def historical_evaluation(evaluation):
    legacy = evaluation['p5_regression']
    p9 = evaluation['p9_long_regression']
    control = load(legacy['protocol'])
    assert_old = control['acceptance']
    require([control['episode_limit_s'], assert_old['train_complete_min'], assert_old['validation_complete_min'],
             assert_old['first_walk_complete'], assert_old['first_walk_mean_pelvis_position_error_m'],
             assert_old['first_walk_mean_joint_absolute_error_rad'], control['first_walk']]
            == [legacy['ordinary_time_limit_s'], legacy['min_train_complete'], legacy['min_validation_complete'],
                legacy['first_walk_must_complete'], legacy['first_walk_pelvis_mean_3d_max_m'],
                legacy['first_walk_joint_mae_max_rad'], legacy['first_walk']], 'P5 protocol mismatch')
    old_long = load(p9['protocol'])
    limits = old_long['acceptance']
    require([old_long['episode_limit_s'], old_long['first_walk'], limits['first_walk_complete'],
             limits['first_walk_mean_pelvis_position_error_m'], limits['first_walk_mean_joint_absolute_error_rad']]
            == [p9['ordinary_time_limit_s'], p9['clip_id'], p9['nominal_must_naturally_complete'],
                p9['nominal_pelvis_mean_3d_max_m'], p9['nominal_joint_mae_max_rad']], 'P9 long protocol mismatch')
    p8 = load(legacy['p8_nominal_reference'])
    require(p8['actor_sha256'] == ACTOR_EXPECTED and len(p8['episodes']) == 48, 'P8 actor or episode count differs')
    require({split: {cat: entry['complete'] for cat, entry in info['categories'].items()}
             for split, info in p8['splits'].items()} == legacy['p8_category_complete_counts'], 'P8 category totals differ')
    p5_long = []
    p5_path = Path(RUN_CHECKPOINT).parents[1]
    for seed in p9['report_by_seed']:
        evidence = p5_path / f'evaluation-p9-p5-long-20261125-seed-{seed}-iter-002048-full/report.json'
        report = load(evidence)
        episode, = report['episodes']
        require(episode['seed'] == seed and episode['clip_id'] == p9['clip_id'], 'P5 long historical evidence differs')
        p5_long.append(dict(evidence=file_record(evidence), **{k: episode[k] for k in (
            'seed', 'clip_id', 'steps', 'seconds', 'complete', 'termination_terms', 'pelvis_mean_m',
            'joint_mae_rad', 'pelvis_horizontal_mean_m', 'pelvis_horizontal_final_m')}))
    return dict(p8_nominal=dict(evidence=file_record(legacy['p8_nominal_reference']), splits=p8['splits']),
                p5_p9_long=p5_long, new_closed_loop_runs=0)


def exposure(data):
    settings = data['split']
    rows = {}
    train, validation, review = set(), set(), set()
    for path in settings['history_manifests'] + settings['history_additional_conservative_exclusion']:
        document = load(path)
        for clip in document['clips']:
            member, actor = clip['member'], clip['source_group']
            info = rows.setdefault(member, dict(actor=actor, notices=[]))
            require(info['actor'] == actor, f'Conflicting historical actor: {member}')
            role = clip.get('split') if path in settings['history_manifests'] else None
            target = {'train': train, 'validation': validation}.get(role, review)
            target.add(actor)
            info['notices'].append(dict(path=path, clip_id=clip['clip_id'], role=role or 'review'))
    exposed = train | validation | review
    require(set(settings['required_historical_validation_actors']) <= validation, 'Required historical validation source absent')
    return dict(train_actors=sorted(train), validation_actors=sorted(validation),
                additional_review_only_actors=sorted(review - train - validation),
                independent_test_excluded_actors=sorted(exposed), members=rows)


def check_ledgers(run, tally, calibration, exposure_rows):
    start = time.monotonic()
    scan = load(run / 'archive_scan.json')
    members = {}
    types = Counter()
    member_bytes = 0
    for ordinal, entry in enumerate(read_lines(run / 'archive_members.jsonl'), 1):
        require(entry['ordinal'] == ordinal, 'Archive ordinals must be consecutive')
        types[entry['kind']] += 1
        if entry['kind'] == 'candidate':
            members[ordinal] = (entry['path'], entry['bytes'])
            member_bytes += entry['bytes']
    require(types == scan['kinds'] and sum(types.values()) == scan['total_members']
            and member_bytes == scan['candidate_member_bytes'], 'Member index totals differ')
    errors = Counter(row['kind'] for row in read_lines(run / 'exceptions.jsonl'))
    require(all(tally['counts'].get(key, 0) == value for key, value in errors.items()), 'Exception totals differ')
    join = tally['join']
    require(len(members) == join['archive_candidate_members']
            == join['unique_matches'] + join.get('ambiguous_archive_members', 0) + join.get('archive_members_without_metadata', 0)
            and tally['counts']['metadata_records'] == (
                join['unique_matches'] + join.get('ambiguous_metadata_records', 0) + join.get('metadata_records_without_archive', 0)
                + errors['invalid_metadata_path'] + errors['malformed_metadata_record']), 'Join counts do not balance')
    expected_samples = {sample['member']: sample for sample in calibration['clips']}
    segment_metrics = Counter()
    long_paths = {}
    stable_ids = set()
    metadata_records = set()
    history_found = set()
    long_unexposed = {s: set() for s in LONG_SECONDS}
    for row in read_lines(run / 'segments.jsonl'):
        path = row['member']
        archive_path, size = members[row['archive_ordinal']]
        record = row['metadata']['metadata_record']
        require(path == archive_path and row['stable_id'] not in stable_ids and record not in metadata_records
                and set(META_FIELDS) <= set(row['metadata']), 'Segment is not a unique join')
        stable_ids.add(row['stable_id'])
        metadata_records.add(record)
        if path in exposure_rows['members']:
            require(row['metadata']['take_actor'] == exposure_rows['members'][path]['actor'], f'Historical actor differs: {path}')
            history_found.add(path)
        if path in expected_samples:
            sample = expected_samples.pop(path)
            require(row['raw_csv_check'] == sample['raw_csv_check'] and size == sample['raw_bytes'],
                    f'Sample frame and archive byte correspondence differs: {path}')
            require(file_record(sample['raw_file'])['sha256'] == sample['raw_sha256']
                    and file_record(run / sample['npz'])['sha256'] == sample['npz_sha256'], f'Sample bytes differ: {path}')
        duration = row['duration']
        if duration is not None:
            frames = duration['metadata_frames_120hz']
            require(duration == durations(frames), 'Segment duration formula differs')
            segment_metrics.update(clips=1, frames_120hz=frames, estimated_frames_50hz=duration['estimated_frames_50hz'])
            if duration['metadata_span_s'] >= min(LONG_SECONDS):
                long_paths[path] = (row['stable_id'], duration, row['archive_ordinal'], record)
    require(len(stable_ids) == join['unique_matches'] and not expected_samples
            and history_found == set(exposure_rows['members']), 'Sample or historical source is absent from ledger')
    require(all(tally['durations'][key] == value for key, value in segment_metrics.items()), 'Segment frame totals differ')
    require(sum(row['clips'] for row in tally['categories'].values()) == segment_metrics['clips'], 'Category totals differ')
    unexposed_walk_counts = Counter()
    long_counts = {s: Counter() for s in LONG_SECONDS}
    excluded_actors = set(exposure_rows['independent_test_excluded_actors'])
    for row in read_lines(run / 'long_candidates.jsonl'):
        require(long_paths.pop(row['member']) == (row['stable_id'], row['duration'], row['archive_ordinal'], row['metadata_record']),
                'Long candidate index differs from the segment record')
        reached = [s for s in LONG_SECONDS if row['duration']['metadata_span_s'] >= s]
        require(reached == row['reached_seconds'], 'Long candidate duration categories differ')
        for s in reached:
            long_counts[s]['all_categories'] += 1
            long_counts[s]['metadata_walk_candidates'] += row['metadata_walk_candidate']
            long_counts[s]['metadata_walk_originals'] += row['metadata_walk_candidate'] and row['is_mirror'] == 'False'
            long_counts[s]['walk_raw_csv_checked'] += row['metadata_walk_candidate'] and row['raw_csv_check'] is not None
            if row['metadata_walk_candidate'] and row['is_mirror'] == 'False' and row['actor'] not in excluded_actors:
                unexposed_walk_counts[s] += 1
                long_unexposed[s].add(row['actor'])
    require(not long_paths and all(tally['long_candidates'][str(s)].get(k, 0) == v
                                  for s, values in long_counts.items() for k, v in values.items()), 'Long candidate totals differ')
    return dict(archive_rows=sum(types.values()), segment_rows=len(stable_ids), exceptions_rows=sum(errors.values()),
                long_rows=long_counts[min(LONG_SECONDS)]['all_categories'], checked_samples=len(calibration['clips']),
                historical_members_matched=len(history_found),
                walk_originals_outside_known_actor_exposure={
                    s: dict(clips=unexposed_walk_counts[s], actors=len(long_unexposed[s])) for s in LONG_SECONDS},
                elapsed_s=time.monotonic() - start)


def resource_budget(inventory, sample, host):
    frames = inventory['reconciliation']['durations']['estimated_frames_50hz']
    clips = inventory['reconciliation']['durations']['clips']
    raw_bytes = inventory['archive_scan']['candidate_member_bytes']
    raw_sample = sum(c['raw_bytes'] for c in sample['clips'])
    npz_sample = sum(c['npz_bytes'] for c in sample['clips'])
    sample_frames = sum(c['target_frames'] for c in sample['clips'])
    per_frame = npz_sample / sample_frames
    sample_max = max(c['npz_bytes'] / c['target_frames'] for c in sample['clips'])
    array_floor = frames * 71 * 4
    pack = array_floor + clips * 8
    npz_point = math.ceil(frames * per_frame)
    disk_quote_per_frame = max(math.ceil(sample_max), 284)
    npz_quote = frames * disk_quote_per_frame
    chunk_raw = 2 * GIB
    chunk_frames = 4_000_000
    chunk_clips = 4096
    chunk_npz = chunk_frames * disk_quote_per_frame
    chunk_pack = chunk_frames * 284 + 8 * chunk_clips
    temporary = chunk_raw + chunk_npz + chunk_pack
    checkpoint = inventory['inputs']['checkpoint']
    weights = sum(checkpoint['files'][path]['actual'].get('bytes', 0)
                  for path in ('actor.pt', 'critic.pt', 'world_model.pt'))
    context_width = max((field['columns'][1] for field in checkpoint['replay_sim_context'] or []), default=0)
    return dict(
        basis='Full unique joins with v004 frame estimates before filtering. Sample compression is a projection, not a capacity limit.',
        samples=dict(clips=len(sample['clips']), raw_bytes=raw_sample, target_frames=sample_frames,
                     measured_npz_bytes=npz_sample, mean_npz_bytes_per_frame=per_frame,
                     highest_sample_npz_bytes_per_frame=sample_max),
        disk=dict(raw_archive_already_on_disk_bytes=inventory['archive_scan']['bytes'],
                  possible_total_raw_csv_member_bytes=raw_bytes, full_npz_point_estimate_bytes=npz_point,
                  full_npz_planning_quote_bytes=npz_quote, packed_float32_reference_floor_bytes=array_floor,
                  packed_array_plus_int64_motion_ends_bytes=pack,
                  retained_outputs_npz_and_pack_planning_bytes=npz_quote + pack,
                  conversion_ledger_and_fs_allocation_allowance_bytes=2 * GIB,
                  temporary_peak_estimate_bytes=temporary,
                  retained_outputs_plus_peak_and_allowance_bytes=npz_quote + pack + temporary + 2 * GIB),
        initial_limits=dict(archive_readers=1, cpu_conversion_workers=2, in_flight_chunks=1,
                            max_raw_chunk_bytes=chunk_raw, max_target_chunk_frames=chunk_frames,
                            max_clips_per_chunk=chunk_clips, projected_max_chunk_npz_bytes=chunk_npz,
                            projected_max_chunk_pack_bytes=chunk_pack,
                            disk_reserve_bytes=40 * GIB, host_available_reserve_bytes=12 * GIB,
                            stop_conditions=['Before each chunk require disk available >= reserve + quoted writes for the next chunk and verify space continuously.',
                                             'Pause on host available RAM below reserve, sustained swap growth, output exceeding quoted bytes, or a source/count verification failure.',
                                             'Keep one forward archive decode; apply backpressure when the in-flight chunk fills. Reuse only checked completed outputs.']),
        host=dict(checked_at=host['started_at'], disk=host['disk'], memory=host['host_memory'], gpu=host['gpu']),
        extra_costs=dict(npz_loader_host_reference_min_during_concat_bytes=2 * array_floor,
                         packed_loader_host_reference_copy_bytes=array_floor,
                         device_reference_copy_bytes=array_floor,
                         motion_end_idx_additional_bytes_per_host_or_device=8 * clips,
                         serialized_model_weight_bytes_proxy=weights,
                         optimizer_two_float32_moment_arrays_proxy_bytes=2 * weights,
                         model_gradient_proxy_bytes=weights,
                         replay_base_excluding_sim_context_and_sampling_bytes=512 * 512 * (4 * (71 + 29 + 29 + 93) + 8 + 2),
                         replay_sim_context_width=context_width,
                         replay_sim_context_bytes=512 * 512 * 4 * context_width,
                         replay_extra='Sampled windows and indexing temporaries are additional.',
                         simulation='State, contacts, rendering/evaluation buffers and Warp allocations vary by environment count and contacts; measure separately in FS2.',
                         cache='CUDA allocator, compiler graphs/kernels, retained transfers, OS page cache and filesystem index; measure active/reserved peaks separately.',
                         historical_p9_process_peak_mib=2982,
                         historical_p9_evidence='docs/stages/P9_motion_expansion.md',
                         loader_source='../mjlab_research/src/mjlab/tasks/tracking/mdp/commands.py'),
        measured_full_load=False, measured_training_capacity=False,
    )


def assemble(run):
    data, evaluation = load(DATA), load(EVAL)
    split = data['split']
    protocol_paths = {DATA, EVAL, PROFILE, data['robot_control_reference'], *split['history_manifests'],
                      *split['history_eval_inputs'], *split['history_additional_conservative_exclusion'],
                      evaluation['p5_regression']['protocol'], evaluation['p9_long_regression']['protocol'],
                      evaluation['p9_long_regression']['historical_acceptance_protocol'],
                      'configs/eval/p9_added.json', 'configs/eval/p9_expanded.json',
                      *[str(path) for path in Path('configs/data').glob('bones_seed*.txt')]}
    require(split['evaluation_protocol'] == EVAL and evaluation['data_protocol'] == DATA,
            'Data and evaluation protocol links differ')
    require(data['revision'] == load(PROFILE)['revision'] and evaluation['comparison_checkpoint'] == RUN_CHECKPOINT,
            'Source revision or evaluation checkpoint differs')
    require(sum(data['time_and_arrays']['float32_widths'].values()) == 71, 'Reference width differs')
    require([evaluation['nominal_seed'], evaluation['startup_variation_seed']] == [42, 43], 'Evaluation seeds differ')
    require(data['time_and_arrays']['source_hz'] == 120 and data['time_and_arrays']['target_hz'] == 50, 'Frame rates differ')
    host, sample, tally = (load(run / filename) for filename in ('host_resources.json', 'calibration.json', 'reconciliation.json'))
    require(set(data['source_metadata_columns']) <= set(tally['metadata_columns']), 'Data protocol metadata columns missing')
    for key in ('excluded_archive_member', 'invalid_metadata_path', 'malformed_metadata_record', 'unresolved_source',
                'unresolved_mirror_parent', 'unusable_metadata_frame_count', 'duplicate_archive_path',
                'duplicate_metadata_path', 'ambiguous_join', 'archive_without_metadata', 'metadata_without_archive'):
        tally['counts'].setdefault(key, 0)
    for key in ('ambiguous_archive_members', 'ambiguous_metadata_records', 'archive_members_without_metadata',
                'metadata_records_without_archive', 'duplicate_archive_extra_members', 'duplicate_metadata_extra_records'):
        tally['join'].setdefault(key, 0)
    hist = historical_evaluation(evaluation)
    heard = exposure(data)
    checks = check_ledgers(run, tally, sample, heard)
    pins = source_and_checkpoint(run, data, protocol_paths - {DATA, EVAL})
    pending = [item for item, definition in data['screening']['layer_2']['pending'].items() if definition['status'] == 'unlocked']
    if split['near_duplicate_detection']['status'] == 'unlocked':
        pending.append('cross_source_near_duplicate_metric')
    issues = pins['issues'] + pending
    if not host['gpu']:
        issues.append('host_gpu_snapshot_missing')
    if len(sample['clips']) > 12 or sample['physics_step_s'] != 0.005 or sample['decimation'] != 4:
        issues.append('calibration_control_or_scope_differs')
    test_log = run / 'verification.log'
    tests_passed = test_log.is_file() and test_log.read_text().rstrip().endswith('\nOK')
    if not tests_passed:
        issues.append('fixture_and_project_tests_missing_or_failed')
    checks['project_unit_tests_passed'] = tests_passed
    inventory = dict(finished_at=now(), stage='FS0', passed=not issues, release_fs1=not issues,
                     revision=data['revision'], inputs=pins, archive_scan=load(run / 'archive_scan.json'),
                     reconciliation=tally, historical_evaluation=hist, output_checks=checks,
                     pending_items=issues, protocols=[dict(**file_record(path), protocol=load(path)['protocol']) for path in (DATA, EVAL)],
                     evidence=dict(member_ledger='archive_members.jsonl', segment_ledger='segments.jsonl',
                                   exceptions='exceptions.jsonl', long_candidates='long_candidates.jsonl',
                                   host_resources='host_resources.json', budget='resource_budget.json',
                                   calibration='calibration.json', historical_exposure='historical_exposure.json',
                                   verification_manifest='fs0_files.json'),
                     unstated_source_crop_coordinates='v004 lacks verified original-take crop coordinates',
                     comparison_paper=dict(raw_segments=142220, screened_segments=129514,
                                           source='https://arxiv.org/pdf/2610.28480v3#page=17'))
    require(not any((run / name).exists() for name in ('historical_exposure.json', 'resource_budget.json', 'inventory.json')),
            'An FS0 report already exists at this path')
    save(run / 'historical_exposure.json', heard)
    save(run / 'resource_budget.json', resource_budget(inventory, sample, host))
    save(run / 'inventory.json', inventory)
    print(json.dumps(dict(passed=inventory['passed'], open_items=issues, product_checks=checks)))


def seal(run):
    path = run / 'fs0_files.json'
    inventory = load(run / 'inventory.json')
    listed = ('archive_members.jsonl', 'archive_scan.json', 'segments.jsonl', 'reconciliation.json',
              'exceptions.jsonl', 'long_candidates.jsonl', 'calibration.json', 'historical_exposure.json',
              'host_resources.json', 'resource_budget.json', 'inventory.json', 'verification.log', 'reproduce.md')
    included = [run / name for name in listed] + sorted((run / 'samples').glob('*.npz'))
    included += [DATA, EVAL, 'data_tools/fs0_inventory.py', 'data_tools/fs0_calibration.py',
                 'data_tools/fs0_report.py', 'tests/test_fs0_inventory.py', 'docs/stages/FS0_bones_seed_inventory.md',
                 'docs/STATUS.md']
    records = [file_record(p) for p in included]
    require(all('sha256' in record for record in records), 'FS0 artifact missing')
    require(all(any(r['path'] == p['path'] and matches(r, p) for r in records) for p in inventory['protocols']),
            'Inventory-to-protocol reference differs')
    save(path, dict(schema_version=1, created_at=now(), root=str(Path.cwd()), files=records))


def verify_seal(run):
    manifest = load(run / 'fs0_files.json')
    for row in manifest['files']:
        require(matches(file_record(row['path']), row), f"FS0 artifact differs: {row['path']}")
    print(f"Verified {len(manifest['files'])} files")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('snapshot', 'assemble', 'seal', 'verify'))
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    if args.action == 'snapshot':
        save(args.run / 'host_resources.json', resources())
    else:
        {'assemble': assemble, 'seal': seal, 'verify': verify_seal}[args.action](args.run)


if __name__ == '__main__':
    main()
