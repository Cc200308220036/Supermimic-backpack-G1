"""Read the official G1 archive in one pass without materializing its members."""

import argparse
import csv
import gzip
import hashlib
import json
import re
import tarfile
import time
from collections import Counter, defaultdict
from pathlib import Path

SOURCE_FPS = 120
TARGET_FPS = 50
LONG_SECONDS = (10, 15, 20, 30)
META_FIELDS = (
    'move_g1_path', 'move_name', 'filename', 'move_duration_frames', 'category', 'package',
    'take_actor', 'actor_uid', 'take_org_name', 'take_name', 'take_date', 'take_day_part',
    'is_mirror', 'content_name', 'content_type_of_movement', 'content_props',
    'content_horizontal_move', 'content_vertical_move', 'content_uniform_style',
)


def normalized_path(name):
    parts = name.split('/')
    if (not name or name.startswith('/') or '\\' in name or '..' in parts
            or any(ord(char) < 32 or ord(char) == 127 for char in name)):
        return None
    return '/'.join(part for part in parts if part not in ('', '.'))


def g1_csv_path(path):
    return bool(path and path.startswith('g1/csv/') and path.endswith('.csv'))


def write_line(stream, row):
    stream.write(json.dumps(row, ensure_ascii=True, separators=(',', ':'), allow_nan=False) + '\n')


def read_lines(path):
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            yield json.loads(line)


class CompressedInput:
    def __init__(self, stream):
        self.stream = stream
        self.digest = hashlib.sha256()
        self.bytes_read = 0

    def read(self, size):
        block = self.stream.read(size)
        self.digest.update(block)
        self.bytes_read += len(block)
        return block


def scan_archive(path, output):
    start = time.monotonic()
    kinds = Counter()
    candidate_bytes = 0
    candidate_max = 0
    with path.open('rb') as source, output.open('x', encoding='utf-8') as out:
        compressed = CompressedInput(source)
        with gzip.GzipFile(fileobj=compressed) as expanded:
            with tarfile.open(fileobj=expanded, mode='r|', bufsize=1024 * 1024) as archive:
                for ordinal, member in enumerate(archive, 1):
                    normalized = normalized_path(member.name)
                    if normalized is None or (not normalized and not member.isdir()):
                        kind = 'unsafe_path'
                    elif member.isdir():
                        kind = 'directory'
                    elif member.type not in (tarfile.REGTYPE, tarfile.AREGTYPE):
                        kind = 'non_regular'
                    elif not g1_csv_path(normalized):
                        kind = 'other_regular'
                    else:
                        kind = 'candidate'
                        candidate_bytes += member.size
                        candidate_max = max(candidate_max, member.size)
                    kinds[kind] += 1
                    write_line(out, dict(ordinal=ordinal, name=member.name, path=normalized,
                                         kind=kind, tar_type=member.type.hex(), bytes=member.size,
                                         link_target=member.linkname or None))

                # The iterator stops at the first end block. Check the second block,
                # remaining tar padding and gzip trailer before publishing the summary.
                padding_bytes = 0
                while block := archive.fileobj.read(1024 * 1024):
                    if block.count(0) != len(block):
                        raise ValueError('Nonzero data after first tar end block')
                    padding_bytes += len(block)
                if padding_bytes < 512 or padding_bytes % 512:
                    raise ValueError(f'Incomplete tar end/padding: {padding_bytes} bytes')

        if compressed.bytes_read != path.stat().st_size:
            raise ValueError('Compressed input changed size or was not read to EOF')
    return dict(total_members=sum(kinds.values()), kinds=dict(kinds),
                candidate_member_bytes=candidate_bytes, max_candidate_member_bytes=candidate_max,
                bytes=compressed.bytes_read, sha256=compressed.digest.hexdigest(),
                tar_trailing_zero_bytes=padding_bytes, elapsed_s=time.monotonic() - start)


def provenance(row):
    reasons = []
    if not re.fullmatch(r'A[0-9]+', row['take_actor']) or row['take_actor'] != row['actor_uid']:
        reasons.append('missing_or_conflicting_actor')
    if (not row['take_org_name'] or not row['take_name'] or not row['take_day_part']
            or not re.fullmatch(r'[0-9]{6}', row['take_date'])):
        reasons.append('incomplete_take_fields')
    if row['is_mirror'] not in ('True', 'False'):
        reasons.append('unknown_mirror_flag')
    return reasons


def original_take_key(row):
    return [row[key] for key in ('take_actor', 'take_date', 'take_day_part', 'take_org_name')]


def mirror_peer_path(path, is_mirror):
    if is_mirror == 'True':
        return path[:-6] + '.csv' if path.endswith('_M.csv') else None
    return path[:-4] + '_M.csv' if not path.endswith('_M.csv') else None


def mirror_peer(path, row, metadata, archive):
    peer = mirror_peer_path(path, row['is_mirror'])
    other = metadata.get(peer, [])
    if len(other) != 1 or len(archive.get(peer, [])) != 1:
        return None
    candidate = other[0]
    if (provenance(candidate) or candidate['is_mirror'] == row['is_mirror']
            or mirror_peer_path(peer, candidate['is_mirror']) != path
            or original_take_key(candidate) != original_take_key(row)
            or candidate['take_name'] != row['take_name']):
        return None
    return peer


def walk_candidate(row):
    tags = {tag.strip().lower() for tag in row['content_type_of_movement'].split(',')}
    return ('walking' in tags and tags <= {'walking', 'turning'}
            and row['content_horizontal_move'] == '1' and row['content_props'] == '0')


def durations(frames):
    intervals = frames - 1
    return dict(metadata_frames_120hz=frames, metadata_span_s=intervals / SOURCE_FPS,
                estimated_frames_50hz=intervals * TARGET_FPS // SOURCE_FPS + 1)


def aggregate(bins, key, duration):
    frames = duration['metadata_frames_120hz']
    bins[key].update(clips=1, frames_120hz=frames, intervals_120hz=frames - 1,
                     estimated_frames_50hz=duration['estimated_frames_50hz'])


def reconcile(run, metadata_path, revision, calibration=None):
    start = time.monotonic()
    scan = json.loads((run / 'archive_scan.json').read_text())
    samples = {row['member']: row for row in (calibration or {}).get('clips', [])}
    archive = defaultdict(list)
    metadata = defaultdict(list)
    counts = Counter()
    types = Counter()
    pairs = Counter()
    duration_bins = Counter()
    intervals_histogram = Counter()
    actors = set()
    take_keys = set()
    totals = defaultdict(Counter)
    categories = defaultdict(Counter)
    movements = defaultdict(Counter)
    long_stats = {s: Counter() for s in LONG_SECONDS}
    walk_actors = {s: set() for s in LONG_SECONDS}

    with (run / 'exceptions.jsonl').open('x', encoding='utf-8') as exceptions, \
            (run / 'segments.jsonl').open('x', encoding='utf-8') as segments, \
            (run / 'long_candidates.jsonl').open('x', encoding='utf-8') as long_list:
        def exception(kind, **details):
            counts[kind] += 1
            write_line(exceptions, dict(kind=kind, **details))

        for entry in read_lines(run / 'archive_members.jsonl'):
            types[entry['kind']] += 1
            if entry['kind'] == 'candidate':
                archive[entry['path']].append(entry['ordinal'])
            elif entry['kind'] in {'unsafe_path', 'non_regular'}:
                exception('excluded_archive_member', **{k: v for k, v in entry.items() if k != 'kind'},
                          archive_kind=entry['kind'])
        if types != scan['kinds']:
            raise ValueError('Archive member list does not match completed scan')

        with metadata_path.open(newline='', encoding='utf-8-sig') as source:
            reader = csv.DictReader(source, strict=True)
            header = reader.fieldnames
            if len(set(header or ())) != len(header or ()) or not set(META_FIELDS) <= set(header or ()):
                raise ValueError('Unexpected metadata columns')
            for row_number, row in enumerate(reader, 2):
                counts['metadata_records'] += 1
                if None in row or any(value is None for value in row.values()):
                    exception('malformed_metadata_record', metadata_record=row_number,
                              raw_path=row.get('move_g1_path'))
                    continue
                path = normalized_path(row['move_g1_path'])
                if not g1_csv_path(path):
                    exception('invalid_metadata_path', metadata_record=row_number,
                              raw_path=row['move_g1_path'])
                    continue
                metadata[path].append(dict(metadata_record=row_number,
                                           **{key: row[key] for key in META_FIELDS}))

        for path in sorted(archive.keys() | metadata.keys()):
            ordinals = archive.get(path, [])
            rows = metadata.get(path, [])
            row_numbers = [row['metadata_record'] for row in rows]
            pairs['archive_candidate_members'] += len(ordinals)
            pairs['metadata_records_with_valid_g1_path'] += len(rows)
            pairs['archive_members_with_metadata_path'] += len(ordinals) if rows else 0
            pairs['metadata_records_with_archive_path'] += len(rows) if ordinals else 0
            ref = dict(path=path, archive_ordinals=ordinals, metadata_records=row_numbers)
            if len(ordinals) > 1:
                exception('duplicate_archive_path', **ref)
                pairs['duplicate_archive_extra_members'] += len(ordinals) - 1
            if len(rows) > 1:
                exception('duplicate_metadata_path', **ref, rows=rows,
                          selected_metadata_fields_conflict=any(
                              any(row[key] != rows[0][key] for key in META_FIELDS) for row in rows[1:]))
                pairs['duplicate_metadata_extra_records'] += len(rows) - 1
            if not ordinals:
                exception('metadata_without_archive', **ref, rows=rows)
                pairs['metadata_records_without_archive'] += len(rows)
            elif not rows:
                exception('archive_without_metadata', **ref)
                pairs['archive_members_without_metadata'] += len(ordinals)
            elif len(ordinals) != 1 or len(rows) != 1:
                exception('ambiguous_join', **ref)
                pairs['ambiguous_archive_members'] += len(ordinals)
                pairs['ambiguous_metadata_records'] += len(rows)
            else:
                pairs['unique_matches'] += 1
            if len(ordinals) != 1 or len(rows) != 1:
                continue

            row = rows[0]
            source_issues = provenance(row)
            take_key = None if source_issues else original_take_key(row)
            if source_issues:
                exception('unresolved_source', **ref, reasons=source_issues, row=row)
            if row['take_org_name'] != row['take_name']:
                counts['original_and_published_take_name_differ'] += 1
            peer = None if source_issues else mirror_peer(path, row, metadata, archive)
            if peer is None and row['is_mirror'] == 'True':
                source_issues.append('unresolved_mirror_parent')
                exception('unresolved_mirror_parent', **ref, row=row)
            counts['records_with_confirmed_mirror_peer'] += peer is not None
            counts['records_with_unresolved_source'] += bool(source_issues)
            frames_raw = row['move_duration_frames']
            frames = int(frames_raw) if re.fullmatch(r'[0-9]+', frames_raw) else 0
            duration = durations(frames) if frames >= 2 else None
            entry = dict(stable_id=f'{revision}:{path}', archive_ordinal=ordinals[0], metadata=row,
                         member=path, duration=duration, source_issues=source_issues,
                         original_take_key=take_key,
                         mirror_peer=peer, raw_csv_check=samples.get(path, {}).get('raw_csv_check'))
            write_line(segments, entry)
            if duration is None:
                exception('unusable_metadata_frame_count', **ref, value=frames_raw)
                continue
            aggregate(totals, 'duration_eligible', duration)
            aggregate(categories, row['category'], duration)
            aggregate(movements, row['content_type_of_movement'], duration)
            if take_key is not None:
                actors.add(row['take_actor'])
                take_keys.add(tuple(take_key))
            span = frames - 1
            intervals_histogram[span] += 1
            bound = next((s for s in LONG_SECONDS if span < s * SOURCE_FPS), None)
            duration_bins[f'under_{bound}_s' if bound else '30_s_or_more'] += 1
            walk = walk_candidate(row)
            reached = [s for s in LONG_SECONDS if span >= s * SOURCE_FPS]
            for s in reached:
                metrics = long_stats[s]
                metrics['all_categories'] += 1
                metrics['metadata_walk_candidates'] += walk
                metrics['metadata_walk_originals'] += walk and row['is_mirror'] == 'False'
                metrics['walk_raw_csv_checked'] += walk and entry['raw_csv_check'] is not None
                if walk and not source_issues:
                    walk_actors[s].add(row['take_actor'])
            if reached:
                write_line(long_list, dict(stable_id=entry['stable_id'], member=path,
                                          archive_ordinal=ordinals[0], metadata_record=row_numbers[0],
                                          duration=duration, reached_seconds=reached,
                                          metadata_walk_candidate=walk, category=row['category'],
                                          movement=row['content_type_of_movement'],
                                          actor=row['take_actor'], is_mirror=row['is_mirror'],
                                          raw_csv_check=entry['raw_csv_check']))

    if (pairs['archive_candidate_members'] != scan['kinds'].get('candidate', 0)
            or pairs['metadata_records_with_valid_g1_path'] + counts['invalid_metadata_path']
            + counts['malformed_metadata_record'] != counts['metadata_records']
            or pairs['unique_matches'] + pairs['ambiguous_archive_members']
            + pairs['archive_members_without_metadata'] != pairs['archive_candidate_members']
            or pairs['unique_matches'] + pairs['ambiguous_metadata_records']
            + pairs['metadata_records_without_archive'] != pairs['metadata_records_with_valid_g1_path']
            or sum(duration_bins.values()) + counts['unusable_metadata_frame_count'] != pairs['unique_matches']):
        raise ValueError('Archive and metadata denominators do not balance')
    for table in (totals, categories, movements):
        for entry in table.values():
            entry['reference_hours'] = entry['intervals_120hz'] / SOURCE_FPS / 3600
    return dict(metadata_columns=header, counts=dict(counts), join=dict(pairs),
                distinct_candidate_paths=len(archive), distinct_metadata_g1_paths=len(metadata),
                content_duplicate_rate=None, content_near_duplicate_rate=None,
                time_basis=dict(source_hz=SOURCE_FPS, target_hz=TARGET_FPS,
                                basis='v004 frame count and documented 120 Hz; per-clip raw checks separately'),
                durations=dict(totals['duration_eligible']), duration_bins=dict(duration_bins),
                duration_histogram_source_intervals=dict(sorted(intervals_histogram.items())),
                categories=dict(categories), movement_labels=dict(movements),
                distinct_actors=len(actors), distinct_metadata_take_keys=len(take_keys),
                long_candidates={s: dict(metrics, actors_with_resolved_source=len(walk_actors[s]))
                                 for s, metrics in long_stats.items()}, elapsed_s=time.monotonic() - start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='step', required=True)
    scan = sub.add_parser('scan')
    scan.add_argument('archive', type=Path)
    scan.add_argument('run', type=Path)
    join = sub.add_parser('reconcile')
    join.add_argument('metadata', type=Path)
    join.add_argument('run', type=Path)
    join.add_argument('--revision', required=True)
    join.add_argument('--calibration', type=Path)
    args = parser.parse_args()
    if args.step == 'scan':
        args.run.mkdir()
        summary = 'archive_scan.json'
        stats = scan_archive(args.archive, args.run / 'archive_members.jsonl')
    else:
        summary = 'reconciliation.json'
        calibration = json.loads(args.calibration.read_text()) if args.calibration else None
        stats = reconcile(args.run, args.metadata, args.revision, calibration)
    with (args.run / summary).open('x', encoding='utf-8') as out:
        out.write(json.dumps(stats, indent=2, allow_nan=False) + '\n')
    print(f'{args.run / summary}: {stats["elapsed_s"]:.3f} s', flush=True)


if __name__ == '__main__':
    main()
