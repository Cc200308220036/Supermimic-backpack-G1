"""Reconcile the completed archive, publish reference lists, and verify them."""

import csv
import time
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from .bones_seed import put_json
from .fs0_inventory import read_lines, walk_candidate, write_line
from .fs1_split import SPLITS, allocate, band, gaps, gather, measures, verify_separation
from .fs1_storage import FS0, STATUSES, Resources, file_record, load, require, verify_block


def review_inputs(run, name):
    path = run / name
    if not path.exists():
        return path, []
    return path, list(read_lines(path))


def indexed_rows(stage, conversion, fingerprint, protocol):
    rows = []
    resources = Resources(stage, load(FS0 / 'resource_budget.json')['initial_limits'])
    resources.sample()
    for block in conversion['blocks']:
        root = stage / f"block-{block['block']:05d}"
        require(root.name == block['relative_path'] and
                file_record(root / 'complete.json') == block['marker'],
                f'Archive receipt and block differ: {root}')
        block_rows = list(read_lines(root / 'segments.jsonl'))
        checked = verify_block(root, block_rows, fingerprint, protocol['time_and_arrays'])
        require(checked['counts'] == block['counts'] and checked['eligible_frames'] == block['eligible_frames'],
                f'Block totals differ from archive summary: {root}')
        for row in block_rows:
            row['block'] = root.name
            for key in ('output_path', 'trace_path'):
                if row.get(key):
                    row[key] = str(root / row[key])
        rows.extend(block_rows)
        resources.sample()
    require(len(rows) == conversion['segments'] and
            [block['block'] for block in conversion['blocks']] == list(range(1, len(conversion['blocks']) + 1)) and
            len({row['stable_id'] for row in rows}) == len(rows) and
            all(a['member_ordinal'] < b['member_ordinal'] for a, b in zip(rows, rows[1:])),
            'Complete ledger counts or order differ')
    return rows, resources.report()


def verified_walk(row, record, coverage):
    require(row['screen_status'] == 'eligible' and row['is_mirror'] is False
            and row['source_span_s'] >= coverage['min_source_span_s_per_clip']
            and walk_candidate(row['metadata']) and not row['historically_exposed_group']
            and record['source_sha256'] == row['source_sha256']
            and record['trace_sha256'] == row.get('trace_sha256') and record['observation'].strip(),
            f"Walking review does not match eligible original: {row['stable_id']}")
    trace = Path(row['trace_path'])
    require(file_record(trace) == dict(bytes=row['trace_bytes'], sha256=row['trace_sha256']),
            f'Walk trace differs: {trace}')
    with np.load(trace, allow_pickle=False) as traces:
        measured = {name: traces[name] for name in ('source', 'target')}
    walk = record['walk_frames_inclusive']
    require(set(walk) == set(measured) and all(walk[name] for name in measured), 'Missing walking frames')
    transitions = record['transitions']
    def interval(values, first, last):
        require(isinstance(first, int) and isinstance(last, int) and 0 <= first < last < len(values),
                'Out of range or empty walking review interval')
        return values[first:last + 1]

    for name, grid in measured.items():
        require(all(first > previous[1] for previous, (first, _last) in zip(walk[name], walk[name][1:])),
                'Walking frame ranges overlap')
        for first, last in walk[name]:
            interval(grid, first, last)
    require(len(walk['source']) == len(walk['target']) and all(
        all(abs(a / 120 - b / 50) <= 1 / 50 for a, b in zip(source, target, strict=True))
        for source, target in zip(walk['source'], walk['target'], strict=True)), 'Walking frames disagree across grids')
    with np.load(row['output_path'], allow_pickle=False) as clip:
        speed = np.linalg.norm(clip['root_lin_vel_w'][:, :2], axis=1)
    speed_samples = np.concatenate([interval(speed, *bounds) for bounds in walk['target']])
    root = measured['source']
    transition_evidence = {}
    for name, item in transitions.items():
        require(name in ('start', 'stop', 'turn') and item['observation'].strip(),
                'Unexpected walking transition review')
        first, last = item['source_frames_inclusive']
        grid = interval(root, first, last)
        transition_evidence[name] = dict(
            item, root_delta_xyz_m=(grid[-1, :3] - grid[0, :3]).tolist(),
            pelvis_unwrapped_yaw_delta_rad=float(grid[-1, 3] - grid[0, 3]),
            pelvis_speed_start_m_s=float(np.linalg.norm(grid[1, :2] - grid[0, :2]) * 120),
            pelvis_speed_end_m_s=float(np.linalg.norm(grid[-1, :2] - grid[-2, :2]) * 120))
    median = float(np.median(speed_samples))
    return dict(record, transitions=transition_evidence,
                walking_median_planar_speed_m_s=median,
                speed_band=band(median, coverage['speed_bands_lower_edges_m_s']),
                walking_sample_count_50hz=len(speed_samples),
                walking_span_s=sum((last - first) / 120 for first, last in walk['source']),
                continuous_csv_frame_range=row['source_frame_index_inclusive'])


def manifest_entry(row):
    return {k: row[k] for k in ('stable_id', 'member_path', 'actor_uid', 'component_id',
                                'original_take_key', 'output_path', 'output_sha256',
                                'output_frames', 'output_span_s', 'source_span_s', 'source_sha256')}


def write_sets(output, rows, suites, eval_protocol):
    extra = eval_protocol['new_natural_long_walk']['episode']['ordinary_limit_extra_control_steps']
    for split in (*SPLITS, 'historical_validation'):
        ordered = [manifest_entry(row) for row in rows if row['split'] == split]
        with (output / (split + '.txt')).open('x', encoding='utf-8') as paths, \
                (output / (split + '.jsonl')).open('x', encoding='utf-8') as clip_list:
            for clip in ordered:
                paths.write(clip['output_path'] + '\n')
                write_line(clip_list, clip)
        if split in suites:
            clips = [dict(manifest_entry(row), walking_evidence=row['walking_evidence'],
                          ordinary_limit_control_steps=row['output_frames'] + extra,
                          source_start_frame=eval_protocol['new_natural_long_walk']['episode']['source_start_frame'])
                     for row in suites[split]]
            put_json(output / f'{split}_natural_long_walk.json',
                     dict(split=split, protocol=eval_protocol['protocol'], clips=clips))


def write_ledger(output, rows):
    stats = defaultdict(Counter)
    with ExitStack() as context:
        def ledger(name):
            return context.enter_context((output / f'{name}.jsonl').open('x', encoding='utf-8'))

        all_rows = ledger('segments')
        by_status = {state: ledger(state) for state in sorted(STATUSES)}
        for row in rows:
            status = row['screen_status']
            split = row['split'] or ''
            write_line(all_rows, row)
            write_line(by_status[status], row)
            values = stats[status, split, row['category']]
            values.update(segments=1, source_frames=row['source_frames'],
                          validated_source_frames=row['source_frames'] if row['geometry'] else 0,
                          source_intervals=max(0, row['source_frames'] - 1) if row['geometry'] else 0,
                          reference_frames=row['output_frames'] if row['output_path'] else 0,
                          reference_intervals=row['output_frames'] - 1 if row['output_path'] else 0)
    with (output / 'counts.csv').open('x', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(('status', 'split', 'category', 'segments', 'metadata_source_frames',
                         'validated_source_frames', 'source_span_hours', 'output_frames',
                         'output_span_hours', 'control_hours'))
        for key, value in sorted(stats.items()):
            writer.writerow((*key, value['segments'], value['source_frames'], value['validated_source_frames'],
                             value['source_intervals'] / (120 * 3600), value['reference_frames'],
                             value['reference_intervals'] / (50 * 3600),
                             value['reference_frames'] / (50 * 3600)))


def attach_walking_reviews(rows, reviews, coverage):
    by_id = {row['stable_id']: row for row in rows}
    seen = set()
    for record in reviews:
        row = by_id[record['stable_id']]
        require(row['stable_id'] not in seen, 'Repeated walking review')
        seen.add(row['stable_id'])
        if row['historically_exposed_group'] or row['screen_status'] != 'eligible':
            row['walk_review_exclusion'] = 'historical_or_quarantined_component'
            continue
        row['walking_evidence'] = verified_walk(row, record, coverage)


def attach_flight_review(rows, run):
    sample = run / 'flight_sample'
    if not (sample / 'review.json').is_file():
        return
    review = load(sample / 'review.json')
    observed = load(sample / 'measurements.json')
    row = next(row for row in rows if row['stable_id'] == review['stable_id'])
    require(review['recorded_measurements'] == file_record(sample / 'measurements.json')
            and row['source_sha256'] == review['source_sha256'] == observed['source_sha256']
            and row['geometry'] == observed['geometry'] and row['screen_status'] == 'rejected'
            and row['reasons'] == observed['reasons'] and review['observation'].strip(),
            'Supplemental flight review does not match the rejected sample')
    for rate, spans in review['airborne'].items():
        require(spans == row['geometry'][rate]['floating_frame_spans']
                and f'{rate}:backpack_penetration' in row['reasons'], 'Flight frames or hard rejection differ')
    require(set(review['airborne']) == {'120hz', '50hz'}, 'Flight review requires both grids')
    row['review_evidence'] = dict(review, measurement_path=str(sample / 'measurements.json'))
    row['reasons'] = [reason for reason in row['reasons'] if reason not in {
        '120hz:unconfirmed_airborne_or_floating', '50hz:unconfirmed_airborne_or_floating',
        'airborne_annotation_requires_review'}]


def publish(run, stage, protocol, evaluation, fingerprint):
    started = time.monotonic()
    final = stage / 'release'
    if final.exists():
        require(load(final / 'report.json')['inputs'] == fingerprint, 'Existing release inputs differ')
        return
    pending = stage / 'release.pending'
    pending.mkdir(exist_ok=False)
    archive_file = run / 'archive.json'
    conversion = load(archive_file)
    require(conversion['inputs'] == fingerprint and conversion['segments'] == 142220
            and all(conversion['receipt'][key] == fingerprint['archive'][key]
                    for key in ('bytes', 'sha256')),
            'Archive input verification incomplete')
    rows, reload_resources = indexed_rows(stage, conversion, fingerprint, protocol)
    attach_flight_review(rows, run)
    history = load(FS0 / 'historical_exposure.json')
    relations_path, relations = review_inputs(run, 'relationship_reviews.jsonl')
    walk_path, walked = review_inputs(run, 'walking_reviews.jsonl')
    groups, historic, historic_validation, edges = gather(rows, history, relations)
    coverage = evaluation['new_natural_long_walk']['coverage_per_suite']
    attach_walking_reviews(rows, walked, coverage)
    ordered = sorted(rows, key=lambda row: row['stable_id'])
    selected, suites, target = allocate(groups, historic, historic_validation, protocol['split'], coverage)
    separation = verify_separation(rows)
    deficiency = {split: gaps(clips, coverage) for split, clips in suites.items()}
    totals = Counter(row['screen_status'] for row in rows)
    require(sum(totals.values()) == conversion['segments'], 'Terminal dispositions do not reconcile')
    tally = {}
    for split, components in selected.items():
        clips = [row for row in rows if row['split'] == split]
        frames = sum(row['output_frames'] for row in clips)
        tally[split] = dict(segments=len(clips), actors=len({r['actor_uid'] for r in clips}),
                            groups=len(components), frames_50hz=frames,
                            span_hours_50hz=(frames - len(clips)) / (50 * 3600),
                            control_hours=frames / (50 * 3600))
    write_sets(pending, ordered, suites, evaluation)
    write_ledger(pending, ordered)
    put_json(pending / 'blocks.json', conversion['blocks'])
    long_counts = {}
    for row in rows:
        if (row['is_mirror'] is False and row['source_span_s'] is not None and
                row['source_span_s'] >= 20 and walk_candidate(row['metadata'])):
            scope = 'exposed' if row['historically_exposed_group'] else 'unexposed'
            status = row['screen_status']
            count = long_counts.setdefault(scope, {}).setdefault(status, Counter())
            count.update(clips_ge_20=1, clips_ge_30=int(row['source_span_s'] >= 30),
                         reviewed=int(bool(row.get('walking_evidence'))))
    report = dict(
        inputs=fingerprint, archive=file_record(archive_file), terminal_counts=dict(totals),
        groups=len(groups), historical_exposed_groups=len(historic),
        historical_validation_groups=len(historic_validation), relationships=edges,
        holdout_group_target=target, splits=tally, separation=separation,
        natural_walks={split: dict(measured=measures(clips), missing=deficiency[split])
                       for split, clips in suites.items()},
        walking_candidates=long_counts, natural_walk_coverage_pass=not any(deficiency.values()),
        review_files={str(path): file_record(path) for path in (relations_path, walk_path) if path.exists()},
        run_evidence={str(path): file_record(path) for path in (
            run / 'progress.jsonl', run / 'sample/report.json', run / 'fs0_status_at_handoff.md',
            run / 'walking_review_intervals.json', run / 'cache-advice.jsonl',
            run / 'resume_with_cache_advice.py', run / 'repository-tests.log',
            run / 'directed-tests.log', run / 'flight_sample/measurements.json',
            run / 'flight_sample/poses.npz', run / 'flight_sample/review.json') if path.exists()},
        publishing_code={str(path): file_record(path) for path in (
            Path(__file__).resolve(), Path('data_tools/fs1_split.py'),
            Path('data_tools/fs1_walk_review.py'), Path('data_tools/fs1_flight_review.py'),
            Path('tests/test_fs1.py'))},
        reload_resources=reload_resources, elapsed_s=time.monotonic() - started,
        file_manifest={path.name: file_record(path) for path in sorted(pending.iterdir())})
    put_json(pending / 'report.json', report)
    pending.rename(final)


def verify_release(run, stage, protocol, fingerprint):
    from .fs1 import verify_cpu_loader

    start = time.monotonic()
    root = stage / 'release'
    report = load(root / 'report.json')
    require(report['inputs'] == fingerprint and
            report['archive'] == file_record(run / 'archive.json'), 'Release and archive or inputs differ')
    for name, facts in report['file_manifest'].items():
        require(file_record(root / name) == facts, f'Release file differs: {name}')
    require(set(report['file_manifest']) | {'report.json'} == {file.name for file in root.iterdir()},
            'Unexpected final release files')
    for path, facts in (report['publishing_code'] | report['review_files'] | report['run_evidence']).items():
        require(file_record(Path(path)) == facts, f'Release code or review input differs: {path}')
    conversion = load(run / 'archive.json')
    require(load(root / 'blocks.json') == conversion['blocks'], 'Release block index differs')
    rows, resources = indexed_rows(stage, conversion, fingerprint, protocol)
    block_ids = {row['stable_id']: row for row in rows}
    sample = load(run / 'sample/report.json')
    checked_samples = []
    for row in sample['rows']:
        replay = block_ids[row['stable_id']]
        require(all(replay[key] == row[key] for key in ('source_sha256', 'output_sha256',
                    'source_frames', 'output_frames', 'geometry', 'screen_status', 'reasons')),
                f"Sample and archive conversion differ: {row['stable_id']}")
        checked_samples.append(row['stable_id'])
    attach_flight_review(rows, run)
    evaluation = load(Path(protocol['split']['evaluation_protocol']))
    coverage = evaluation['new_natural_long_walk']['coverage_per_suite']
    _, relations = review_inputs(run, 'relationship_reviews.jsonl')
    _, walking = review_inputs(run, 'walking_reviews.jsonl')
    groups, historic, historical_validation, edges = gather(rows[::-1],
        load(FS0 / 'historical_exposure.json'), relations)
    attach_walking_reviews(rows, walking, coverage)
    _, suites, target = allocate(groups, historic, historical_validation, protocol['split'], coverage)
    reconstructed = {split: dict(measured=measures(clips), missing=gaps(clips, coverage))
                     for split, clips in suites.items()}
    passes = not any(value['missing'] for value in reconstructed.values())
    require(reconstructed == report['natural_walks'] and passes == report['natural_walk_coverage_pass']
            and target == report['holdout_group_target'] and edges == report['relationships'],
            'Independent grouping and coverage check differs')
    final = list(read_lines(root / 'segments.jsonl'))
    require(len(final) == conversion['segments'] and
            [row['stable_id'] for row in final] == sorted(block_ids),
            'Final segment identifiers or order differ')
    for row in final:
        block_row = block_ids[row['stable_id']]
        require(row == block_row, f"Final segment differs from replayed allocation: {row['stable_id']}")
    require(Counter(row['screen_status'] for row in final) == report['terminal_counts'],
            'Final dispositions differ')
    require(verify_separation(final) == report['separation'], 'Final split counts or separation differ')
    for status in STATUSES:
        require(all(a == b for a, b in zip(
            (row for row in final if row['screen_status'] == status),
            read_lines(root / f'{status}.jsonl'), strict=True)), f'Final {status} ledger differs')
    selected = {}
    for split in (*SPLITS, 'historical_validation'):
        expected = [manifest_entry(row) for row in final if row['split'] == split]
        paths = (root / f'{split}.txt').read_text().splitlines()
        require(list(read_lines(root / f'{split}.jsonl')) == expected
                and paths == [entry['output_path'] for entry in expected],
                f'Split manifest differs: {split}')
        selected[split] = paths
        if split in report['natural_walks']:
            suite = load(root / f'{split}_natural_long_walk.json')['clips']
            candidate = {row['stable_id']: row for row in final if row['split'] == split
                         and not row['historically_exposed_group'] and row.get('walking_evidence')}
            require([row['stable_id'] for row in suite] == sorted(candidate), 'Suite coverage IDs differ')
            for item in suite:
                row = candidate[item['stable_id']]
                require(item['walking_evidence'] == row['walking_evidence']
                        and item['ordinary_limit_control_steps'] == row['output_frames'] + 50
                        and all(item[k] == v for k, v in manifest_entry(row).items()),
                        'Suite reference or control steps differ')
    paths = [Path(path) for split in SPLITS for path in selected[split][:2]]
    require(len(paths) >= 2, 'Too few references to verify CPU motion boundaries')
    cpu = verify_cpu_loader(paths)
    proof = dict(cpu_loader=cpu, verified_segments=len(final), resources=resources,
                 repeated_sample_ids=checked_samples,
                 checked_blocks=len(conversion['blocks']), elapsed_s=time.monotonic() - start,
                 release_report=file_record(root / 'report.json'),
                 release_fs2=report['natural_walk_coverage_pass'])
    put_json(run / 'publication_verification.json', proof)
    if proof['release_fs2']:
        put_json(stage / 'READY.json', proof)
    print(proof, flush=True)

