"""Show source motion for the long-walk review and register reviewed intervals."""

import argparse
import json
from pathlib import Path

import numpy as np

from .fs0_inventory import read_lines, write_line
from .fs1_storage import FS0, file_record, load, require


def candidates(output, after):
    history = load(FS0 / 'historical_exposure.json')
    exposed = set(history['independent_test_excluded_actors'])
    for path in sorted(output.glob('block-*')):
        marker = path / 'complete.json'
        if not marker.is_file():
            continue
        ledger = path / 'segments.jsonl'
        require(file_record(ledger) == load(marker)['ledger'], f'Block ledger differs: {ledger}')
        for row in read_lines(ledger):
            if (row['member_ordinal'] > after and row.get('trace_path')
                    and row['actor_uid'] not in exposed):
                yield path, row


def trace_values(path, row):
    trace = path / row['trace_path']
    require(file_record(trace) == {'bytes': row['trace_bytes'], 'sha256': row['trace_sha256']},
            f'Block review trace differs: {trace}')
    with np.load(trace, allow_pickle=False) as archive:
        return archive['source']


def show(path, row, full):
    motion = trace_values(path, row)
    velocity = np.linalg.norm(np.gradient(motion[:, :2], 1 / 120, axis=0), axis=1)
    bins = []
    for start in range(0, len(motion), 120):
        end = min(start + 120, len(motion))
        pose = motion[start:end]
        times = velocity[start:end]
        left, right = pose[:, 4:6].T
        relative = left > right
        bins.append(dict(
            second=start // 120, speed_median=round(float(np.median(times)), 3),
            speed_min=round(float(np.min(times)), 3), speed_max=round(float(np.max(times)), 3),
            yaw_change_deg=round(float(np.rad2deg(pose[-1, 3] - pose[0, 3])), 1),
            pelvis_height_range_m=[round(float(v), 3) for v in (pose[:, 2].min(), pose[:, 2].max())],
            higher_foot_changes=int(np.count_nonzero(relative[1:] != relative[:-1])),
        ))
    meta = row['metadata']
    print(row['member_ordinal'], row['member_path'], round(row['source_span_s'], 3))
    print(meta['content_technical_description'], meta['content_short_description'], sep=' | ')
    print('逐秒骨盆水平速度中位数（米/秒）', ' '.join(f"{entry['speed_median']:.2f}" for entry in bins))
    print('逐秒骨盆偏航角变化（度）', ' '.join(f"{entry['yaw_change_deg']:.0f}" for entry in bins))
    print('逐秒较高脚左右切换次数', ' '.join(str(entry['higher_foot_changes']) for entry in bins))
    if full:
        print(json.dumps(bins, ensure_ascii=False))


def register(path, row, review):
    trace_values(path, row)
    walk = {}
    for name, fps, count in (('source', 120, row['source_frames']), ('target', 50, row['output_frames'])):
        walk[name] = [[round(fps * first), min(count - 1, round(fps * last))]
                      for first, last in review['walk_s_inclusive']]
    return dict(stable_id=row['stable_id'], source_sha256=row['source_sha256'],
                trace_sha256=row['trace_sha256'], walk_frames_inclusive=walk,
                observation=review['observation'],
                transitions={name: dict(source_frames_inclusive=[round(120 * a) for a in value['seconds']],
                                        observation=value['observation'])
                             for name, value in review.get('transitions', {}).items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--after', type=int, default=0)
    parser.add_argument('--only', type=int, nargs='+')
    parser.add_argument('--detail', action='store_true')
    parser.add_argument('--register', type=Path)
    parser.add_argument('--records', type=Path)
    args = parser.parse_args()
    if args.register:
        require(args.records is not None, 'Specify the review-record output')
        proposals = {int(key): value for key, value in load(args.register).items()}
        recorded = {}
        for path, row in candidates(args.output, 0):
            ordinal = row['member_ordinal']
            if ordinal in proposals:
                recorded[ordinal] = register(path, row, proposals[ordinal])
        require(recorded.keys() == proposals.keys(), 'Some proposed walks lack checked source traces')
        pending = args.records.with_suffix('.pending')
        with pending.open('w', encoding='utf-8') as stream:
            for row in sorted(recorded.values(), key=lambda value: value['stable_id']):
                write_line(stream, row)
        pending.replace(args.records)
    else:
        for path, row in candidates(args.output, args.after):
            if args.only is None or row['member_ordinal'] in args.only:
                show(path, row, args.detail)


if __name__ == '__main__':
    main()

