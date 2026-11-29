"""Convert and screen the official BONES-SEED G1 archive on the CPU."""

import argparse
import fcntl
import hashlib
import json
import multiprocessing as mp
import os
import signal
import sys
import time
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from .bones_seed import PROFILE, CONTRACT, digest, put_json
from .fs0_inventory import read_lines, write_line
from .fs1_screen import ScreenWorker, prepare_geometry
from .fs1_storage import (
    FS0, Resources, archive_records, block_plan, conversion_rows, file_record, load,
    metadata_rows, require, verify_block,
)

DATA = Path('configs/data/bones_seed_fs0_v2.json')
EVAL = Path('configs/eval/bones_seed_fs0_v2.json')
FS0_RELEASE = Path('runs/bones-full-20261125-inventory-v2')
STATUS = Path('docs/STATUS.md')
COUNT = 142220
ACTORS = 522
PROTOCOL_FINGERPRINTS = {
    DATA: '570c811845fecc6f4bb698eb7191581da6530bded7635291781f4aef4b8add1d',
    EVAL: '6aa34f882778aedf91f530e152036c28110843c050a16ee01118e2977ce248af',
}
_WORKER = None
_STOP = False


def timestamp():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')


def verify_inputs(run):
    receipt = load(FS0_RELEASE / 'inventory.json')
    require(receipt['release_fs1'] is True, 'FS0 did not authorize FS1')
    for item in load(FS0_RELEASE / 'fs0_files.json')['files']:
        path = Path(item['path'])
        wanted = {key: item[key] for key in ('bytes', 'sha256')}
        if path == STATUS and file_record(path) != wanted:
            path = run / 'fs0_status_at_handoff.md'
        require(file_record(path) == wanted, f'FS0 file differs: {path}')
    for path, expected in PROTOCOL_FINGERPRINTS.items():
        require(digest(path) == expected, f'Pinned v2 protocol differs: {path}')

    profile = load(PROFILE)
    protocol = load(DATA)
    require(protocol['revision'] == profile['revision'], 'Source revision differs')
    raw = Path('data/raw/bones_seed') / profile['revision']
    archive, metadata = raw / profile['archive'], raw / profile['metadata']
    p3 = Path(protocol['source_verification']['p3_record']).read_text()
    scan = load(FS0 / 'archive_scan.json')
    require(profile['revision'] in p3 and
            all(str(profile[f'{prefix}_{field}']) in p3
                for prefix in ('archive', 'metadata') for field in ('bytes', 'sha256')),
            'Source profile differs from P3')
    require(archive.stat().st_size == profile['archive_bytes'] == scan['bytes']
            and scan['sha256'] == profile['archive_sha256']
            and scan['kinds']['candidate'] == COUNT, 'Archive identity differs from FS0/P3')
    require(file_record(metadata) == dict(bytes=profile['metadata_bytes'],
                                          sha256=profile['metadata_sha256']),
            'Metadata identity differs from P3')
    return profile, protocol, archive, metadata, scan


def inputs_receipt(profile, protocol, archive, metadata, compilation):
    xml = Path(protocol['robot_xml'])
    files = [
        DATA, EVAL, PROFILE, CONTRACT, FS0 / 'archive_scan.json',
        FS0 / 'archive_members.jsonl', FS0 / 'segments.jsonl', FS0 / 'historical_exposure.json',
        FS0 / 'resource_budget.json', Path('training/backpack_task.py'),
        *[Path('data_tools') / name for name in ('fs1.py', 'fs1_storage.py', 'fs1_screen.py',
                                                'fs1_geometry.c')],
        Path('data_tools/bones_seed.py'), Path('data_tools/fs0_calibration.py'),
        Path('data_tools/fs0_inventory.py'), Path('data_tools/review_bones.py'),
        xml, *sorted(xml.parent.glob('assets/**/*')),
    ]
    return dict(revision=profile['revision'], archive=dict(
        path=str(archive), bytes=profile['archive_bytes'], sha256=profile['archive_sha256']),
        metadata=str(metadata), files={str(p): file_record(p) for p in files if p.is_file()},
        python=sys.version, numpy=np.__version__,
        geometry={key: value for key, value in compilation.items() if key != 'command'})


def init_worker(native, protocol):
    global _WORKER
    _WORKER = ScreenWorker(native, protocol)


def process_one(row, raw, pending, keep_trace=False, evidence=None):
    return _WORKER.process(row, raw, pending, keep_trace, evidence)


def on_stop(signum, frame):
    global _STOP
    _STOP = True


def log_event(run, event, **details):
    row = dict(time=timestamp(), event=event, **details)
    with (run / 'progress.jsonl').open('a', encoding='utf-8') as stream:
        write_line(stream, row)
    print(json.dumps(row, ensure_ascii=False), flush=True)


def compare_sample(result, old):
    require(result['source_sha256'] == old['raw_sha256']
            and result['source_frames'] == old['metadata_frames']
            and result['output_frames'] == old['target_frames']
            and result['source_frame_index_inclusive'] == old['input_frame_index']
            and result['source_span_s'] == old['source_span_s']
            and result['output_span_s'] == old['target_span_s']
            and result['control_duration_s'] == old['target_closed_loop_control_s'],
            f"Sample time or source differs: {old['clip_id']}")
    measurements = ('minimum_foot_height_m', 'max_joint_limit_excess_rad')
    for rate, key in (('120hz', 'source_geometry'), ('50hz', 'target_geometry')):
        now, expected = result['geometry'][rate], old[key]
        for name in measurements:
            np.testing.assert_allclose(now[name], expected[name], rtol=0, atol=1e-10)
        for name, previous in (('backpack_contacts', 'backpack_penetrations_m'),
                               ('non_foot_ground_contacts', 'non_foot_ground_penetrations_m')):
            require(now[name].keys() == expected[previous].keys(),
                    f"Sample contact partners differ: {old['clip_id']}")
            np.testing.assert_allclose(
                [now[name][geom]['depth_m'] for geom in now[name]],
                [expected[previous][geom] for geom in now[name]], rtol=0, atol=1e-10)
        require(now['geometric_touch_entries_s'] == expected['geometric_touch_entries_s'],
                f"Sample geometric touch events differ: {old['clip_id']}")
    required = {'walk_ff_loop_180_001__A021': 'foot_ground_penetration',
                'idle_hands_on_back_start_R_004__A062': 'backpack_penetration'}
    if old['clip_id'] in required:
        reason = required[old['clip_id']]
        require(result['screen_status'] == 'rejected'
                and all(f'{rate}:{reason}' in result['reasons'] for rate in result['geometry']),
                f"Historical rejection did not reproduce: {old['clip_id']}")
    if old['clip_id'] == 'walk_ff_180_R_fast_004__A417':
        require([len(result['geometry'][rate]['geometric_touch_entries_s'][1])
                 for rate in ('120hz', '50hz')] == [17, 15], 'A417 touch counts differ')


def verify_cpu_loader(paths):
    from types import SimpleNamespace

    import torch
    from mjlab.tasks.tracking.mdp.commands import MotionLoader
    from .bones_seed import joint_names
    from .fs1_screen import WIDTHS

    motion = MotionLoader([str(path) for path in paths], SimpleNamespace(joint_names=joint_names()),
                          device='cpu')
    starts, cursor = [], 0
    for path, end in zip(paths, motion.motion_ends.tolist(), strict=True):
        starts.append(cursor)
        with np.load(path) as clip:
            for name in WIDTHS:
                np.testing.assert_array_equal(getattr(motion, name)[cursor:end].numpy(), clip[name])
            require(end - cursor == len(clip['joint_pos']), f'Wrong exclusive clip end: {path}')
        cursor = end
    require(motion.motion_ends.dtype == torch.int64 and cursor == motion.time_step_total,
            'Wrong cumulative reference offsets')
    return dict(starts=starts, exclusive_ends=motion.motion_ends.tolist(), frames=cursor)


def sample(run, output, protocol, metadata, native, fingerprint, limits, compilation):
    start = time.monotonic()
    pending = run / 'sample.pending'
    target = run / 'sample'
    if target.exists():
        require(load(target / 'report.json')['inputs'] == fingerprint, 'Existing sample inputs differ')
        return
    pending.mkdir(exist_ok=False)
    resources = Resources(run, limits)
    resources.sample()
    samples = load(FS0 / 'calibration.json')['clips']
    wanted = {old['member']: old for old in samples}
    selected = {entry['archive_ordinal']: entry['member']
                for entry in read_lines(FS0 / 'segments.jsonl') if entry['member'] in wanted}
    matching_meta = {member: row for member, row in metadata_rows(
        metadata, protocol['source_metadata_columns']).items() if member in wanted}
    # Use exactly the same indexed metadata path as the full conversion.
    rows = conversion_rows(matching_meta, protocol, selected=set(wanted))
    require(len(rows) == len(samples), 'Historical sample paths are missing')
    raw_bytes = 0
    tasks = []
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context('fork'),
                             initializer=init_worker, initargs=(native, protocol)) as pool:
        for ordinal, member in sorted(selected.items()):
            old = wanted[member]
            raw = Path(old['raw_file']).read_bytes()
            raw_bytes += len(raw)
            row = dict(rows[ordinal], member_bytes=len(raw))
            tasks.append((old, pool.submit(process_one, row, raw, pending, True)))
        children = tuple(pool._processes)
        processed = []
        results_start = time.monotonic()
        for old, task in tasks:
            while not task.done():
                resources.sample(children, sum(p.stat().st_size for p in pending.iterdir()))
                time.sleep(.05)
            result = task.result()
            compare_sample(result, old)
            if result['output_path']:
                with np.load(pending / result['output_path']) as actual, np.load(FS0 / old['npz']) as prior:
                    for key in actual.files:
                        np.testing.assert_array_equal(actual[key], prior[key])
            processed.append(dict(result, calibration_clip_id=old['clip_id']))
        processing_s = time.monotonic() - results_start
        resources.sample(children, sum(p.stat().st_size for p in pending.iterdir()))

    references = [pending / row['output_path'] for row in processed if row['output_path']]
    require(len(references) >= 2, 'Insufficient eligible samples to verify clip boundaries')
    cpu = verify_cpu_loader(references)
    geometry_frames = sum(sum(grid['frames'] for grid in row['geometry'].values()) for row in processed)
    frames_per_second = geometry_frames / processing_s
    allowance = load(FS0 / 'resource_budget.json')
    full_frames = 124554605 + 51915358
    report = dict(inputs=fingerprint, compilation=compilation, rows=processed, cpu_loader=cpu,
                  requested_workers=2, raw_bytes=raw_bytes, geometry_frames=geometry_frames,
                  processing_elapsed_s=processing_s, elapsed_s=time.monotonic() - start,
                  clips_per_second=len(processed) / processing_s,
                  two_grid_frames_per_second=frames_per_second,
                  projected_full_geometry_and_conversion_s=full_frames / frames_per_second,
                  projection_basis='Eight historical samples with two workers, includes worker startup and '
                                   'sample output writes; excludes tar input and final grouping',
                  projected_writes_bytes=allowance['disk']['retained_outputs_plus_peak_and_allowance_bytes'],
                  resources=resources.report())
    put_json(pending / 'report.json', report)
    pending.rename(target)
    print(json.dumps({key: report[key] for key in ('geometry_frames', 'elapsed_s',
                     'processing_elapsed_s', 'projected_full_geometry_and_conversion_s', 'resources')}),
          flush=True)


def convert_block(pool, archive, path, block, marker, block_number, resources, limits):
    rows, raw_limit, frames_limit = block
    started = time.monotonic()
    pending = path.with_name(path.name + '.pending')
    # Interrupted attempts are preserved separately with their last progress event.
    if pending.exists():
        pending.rename(path.with_name(f'{path.name}.interrupted.{time.time_ns()}'))
    pending.mkdir()
    counter = Counter()
    raw_bytes = output_bytes = checked_frames = geometry_frames = 0
    budget = limits['projected_max_chunk_npz_bytes'] + limits['projected_max_chunk_pack_bytes']
    resources.sample(next_write_bytes=budget)
    queue = deque()
    children = ()

    def collect_one(stream):
        nonlocal output_bytes, checked_frames, geometry_frames
        task = queue.popleft()
        while not task.done():
            require(not _STOP, 'Operator stop requested')
            resources.sample(children, output_bytes + stream.tell())
            time.sleep(.05)
        row = task.result()
        counter[row['screen_status']] += 1
        if row['screen_status'] == 'eligible':
            checked_frames += row['output_frames']
        geometry_frames += sum(grid['frames'] for grid in row['geometry'].values())
        output_bytes += row.get('output_bytes', 0) + row.get('trace_bytes', 0)
        write_line(stream, row)
        temporary = output_bytes + stream.tell()
        require(temporary <= budget, f'Block {block_number} exceeded {budget} output bytes')
        if sum(counter.values()) % 32 == 0:
            resources.sample(children, temporary)

    ledger = pending / 'segments.jsonl'
    with ledger.open('x', encoding='utf-8') as stream:
        for row in rows:
            require(not _STOP, 'Operator stop requested')
            entry, raw = next(archive)
            require(entry['ordinal'] == row['member_ordinal'], 'Out-of-order matched archive entry')
            raw_bytes += len(raw)
            queue.append(pool.submit(process_one, row, raw, pending))
            if len(queue) >= 6:
                children = tuple(pool._processes)
                collect_one(stream)
        while queue:
            collect_one(stream)
    require(raw_bytes == raw_limit, f'Block {block_number} source bytes differ')
    resources.sample(children, output_bytes + ledger.stat().st_size)
    marker.update(counts=dict(counter), eligible_frames=checked_frames, geometry_frames=geometry_frames,
                  ledger=file_record(ledger), output_bytes=output_bytes,
                  estimated_frames=frames_limit, raw_bytes=raw_bytes)
    verify_block(pending, rows, marker['inputs'], marker['timing'], marker)
    marker['elapsed_s'] = time.monotonic() - started
    put_json(pending / 'complete.json', marker)
    pending.rename(path)
    return marker


def full(run, stage, protocol, metadata, native, fingerprint, limits, archive, scan, budget):
    require(load(run / 'sample/report.json')['inputs'] == fingerprint,
            'Validated sample is required for these exact inputs')
    if (run / 'archive.json').is_file():
        require(load(run / 'archive.json')['inputs'] == fingerprint, 'Completed run inputs differ')
        return
    if (stage / 'READY.json').exists():
        raise ValueError('Target has a completed release')
    started = time.monotonic()
    stage.mkdir(parents=True, exist_ok=True)
    resources = Resources(stage, limits)
    resources.sample(next_write_bytes=budget['disk']['retained_outputs_plus_peak_and_allowance_bytes'])
    metadata = metadata_rows(metadata, protocol['source_metadata_columns'])
    rows = conversion_rows(metadata, protocol)
    require(len(rows) == COUNT and len({row['actor_uid'] for row in rows.values()}) == ACTORS,
            'FS0 clip/actor denominator differs')
    member_file = FS0 / 'archive_members.jsonl'
    blocks = block_plan(rows, member_file, limits)
    timing = protocol['time_and_arrays']
    receipt, stats = {}, Counter()
    total, finished = len(blocks), 0
    block_evidence = []
    log_event(run, 'started', planned_blocks=total, matched_segments=COUNT,
              resources=resources.report(), limits=limits)
    try:
        with ProcessPoolExecutor(max_workers=limits['cpu_conversion_workers'],
                                 mp_context=mp.get_context('fork'), initializer=init_worker,
                                 initargs=(native, protocol)) as pool:
            with_archive = archive_records(archive, read_lines(member_file), scan, receipt)
            for number, block in enumerate(blocks, 1):
                require(not _STOP, 'Operator stop requested')
                path = stage / f'block-{number:05d}'
                rows, _, _ = block
                if path.exists():
                    marker = verify_block(path, rows, fingerprint, timing)
                    for row in read_lines(path / 'segments.jsonl'):
                        require(not _STOP, 'Operator stop requested')
                        entry, raw = next(with_archive)
                        require(entry['ordinal'] == row['member_ordinal']
                                and hashlib.sha256(raw).hexdigest() == row['source_sha256'],
                                f"Replayed source CSV differs: {row['member_path']}")
                        if entry['ordinal'] % 64 == 0:
                            resources.sample()
                    event = 'block_reused'
                else:
                    marker = convert_block(pool, with_archive, path, block, dict(
                        inputs=fingerprint, timing=timing, block=number), number, resources, limits)
                    event = 'block_committed'
                block_evidence.append(dict(block=number, relative_path=path.name,
                                           marker=file_record(path / 'complete.json'),
                                           counts=marker['counts'], eligible_frames=marker['eligible_frames']))
                finished += len(rows)
                stats.update(marker['counts'])
                elapsed = time.monotonic() - started
                log_event(run, event, block=number, processed=finished, remaining=COUNT - finished,
                          counts=dict(stats), block_elapsed_s=marker['elapsed_s'],
                          block_geometry_frames=marker['geometry_frames'],
                          block_frames_per_s=marker['geometry_frames'] / marker['elapsed_s'],
                          segments_per_s=finished / elapsed, elapsed_s=elapsed,
                          resources=resources.report())
            require(next(with_archive, None) is None, 'Unindexed ordinary member after last block')
        require(finished == sum(stats.values()) == COUNT and receipt, 'Incomplete FS1 archive or count')
        put_json(run / 'archive.json', dict(
            inputs=fingerprint, receipt=receipt, blocks=block_evidence, counts=dict(stats),
            elapsed_s=time.monotonic() - started, resources=resources.report(),
            segments=finished))
        log_event(run, 'archive_verified', processed=finished, remaining=0,
                  counts=dict(stats), resources=resources.report())
    except BaseException as exc:
        log_event(run, 'stopped', processed=finished, remaining=COUNT - finished,
                  reason=f'{type(exc).__name__}: {exc}', resources=resources.report(),
                  resume_command=resume_command(run, stage))
        raise


def resume_command(run, stage):
    return f'.venv/Supermimic/bin/python -B -m data_tools.fs1 all --run {run} --output {stage}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('sample', 'convert', 'publish', 'verify', 'all'))
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run, stage = args.run, args.output
    work = Path.cwd().resolve()
    require(all(path.resolve().is_relative_to(work) for path in [run, stage]),
            'FS1 output paths must stay in G1_work')
    run.mkdir(parents=True, exist_ok=True)
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, on_stop)
    with (run / 'job.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        lock.seek(0)
        lock.truncate()
        lock.write(str(os.getpid()) + '\n')
        lock.flush()
        profile, protocol, archive, metadata, scan = verify_inputs(run)
        budget = load(FS0 / 'resource_budget.json')
        limits = budget['initial_limits']
        native, compilation = prepare_geometry(run)
        fingerprint = inputs_receipt(profile, protocol, archive, metadata, compilation)
        put_json(run / 'invocation.json', dict(
            argv=sys.argv, time=timestamp(), inputs=fingerprint, compilation=compilation, limits=limits))
        if args.action in ('sample', 'all'):
            sample(run, stage, protocol, metadata, native, fingerprint, limits, compilation)
        if args.action in ('convert', 'all'):
            full(run, stage, protocol, metadata, native, fingerprint, limits, archive, scan, budget)
        if args.action in ('publish', 'all', 'verify'):
            from .fs1_publish import publish, verify_release
            if args.action != 'verify':
                publish(run, stage, protocol, load(EVAL), fingerprint)
            verify_release(run, stage, protocol, fingerprint)


if __name__ == '__main__':
    main()

