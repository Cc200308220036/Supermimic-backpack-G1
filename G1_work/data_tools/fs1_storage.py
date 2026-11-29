"""Ordered archive input, resource sampling, and resumable FS1 block storage."""

import csv
import gzip
import json
import os
import re
import shutil
import tarfile
import time
from collections import Counter
from pathlib import Path

import numpy as np

from .bones_seed import digest, joint_names
from .fs0_inventory import (
    CompressedInput, SOURCE_FPS, TARGET_FPS, g1_csv_path, normalized_path, read_lines,
)
from .fs1_screen import validate_arrays

FS0 = Path('runs/bones-full-20261125-inventory-v1')
STATUSES = {'eligible', 'rejected', 'quarantined'}


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_record(path):
    return dict(bytes=path.stat().st_size, sha256=digest(path))


def metadata_rows(path, fields):
    rows = {}
    with path.open(newline='', encoding='utf-8-sig') as stream:
        reader = csv.DictReader(stream, strict=True)
        require(reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames)
                and set(fields) <= set(reader.fieldnames), 'Unexpected v004 header')
        for number, row in enumerate(reader, 2):
            member = normalized_path(row['move_g1_path'])
            require(g1_csv_path(member) and member not in rows and None not in row
                    and all(value is not None for value in row.values()),
                    f'Invalid or duplicate v004 path at record {number}: {member}')
            rows[member] = number, {key: row[key] for key in fields}
    return rows


def conversion_rows(metadata, protocol, selected=None):
    segments = {}
    for entry in read_lines(FS0 / 'segments.jsonl'):
        member = entry['member']
        if selected is not None and member not in selected:
            continue
        number, meta = metadata.pop(member)
        require(number == entry['metadata']['metadata_record']
                and all(meta[key] == value for key, value in entry['metadata'].items()
                        if key in meta and key != 'metadata_record'),
                f'FS0 and v004 differ: {member}')
        ordinal = entry['archive_ordinal']
        revision = protocol['revision']
        stable_id = f'{revision}:{member}'
        require(ordinal not in segments and stable_id == entry['stable_id'],
                f'Duplicate ordinal or unstable ID: {ordinal}, {member}')
        frames = int(meta['move_duration_frames']) if re.fullmatch(r'\d+', meta['move_duration_frames']) else 0
        output_frames = (frames - 1) * TARGET_FPS // SOURCE_FPS + 1 if frames >= 2 else 0
        peer = entry['mirror_peer']
        mirror = {'False': False, 'True': True}.get(meta['is_mirror'])
        segments[ordinal] = dict(
            stable_id=stable_id, revision=revision, member_path=member,
            member_ordinal=ordinal, metadata_record_number=number,
            actor_uid=meta['actor_uid'], original_take_key=entry['original_take_key'],
            published_take_name=meta['take_name'], is_mirror=mirror,
            mirror_parent_id=f'{revision}:{peer}' if mirror and peer else None,
            mirror_peer_id=f'{revision}:{peer}' if peer else None,
            source_frame_index_inclusive=None, original_take_frame_range_if_documented=None,
            category=meta['category'], movement_tags=meta['content_type_of_movement'],
            source_frames=frames, source_hz=SOURCE_FPS,
            source_span_s=(frames - 1) / SOURCE_FPS if frames else None,
            output_frames=output_frames, target_hz=TARGET_FPS,
            output_span_s=(output_frames - 1) / TARGET_FPS if output_frames else None,
            control_duration_s=output_frames / TARGET_FPS if output_frames else None,
            metadata=meta, source_issues=entry['source_issues'],
            component_id=None, split=None,
        )
    require(not metadata, f'{len(metadata)} v004 records lack FS0 segments')
    return segments


def member_kind(member, path):
    require(path is not None and bool(path or member.isdir()), f'Unsafe archive path: {member.name!r}')
    if member.isdir():
        return 'directory'
    require(member.type in (tarfile.REGTYPE, tarfile.AREGTYPE),
            f'Unexpected or linked archive member: {member.name!r}')
    require(g1_csv_path(path), f'Unexpected ordinary member: {member.name!r}')
    return 'candidate'


def archive_records(path, members, scan_expected, receipt):
    with path.open('rb') as stream:
        compressed = CompressedInput(stream)
        with gzip.GzipFile(fileobj=compressed) as expanded:
            with tarfile.open(fileobj=expanded, mode='r|', bufsize=1024 ** 2, stream=True) as archive:
                seen = set()
                count = 0
                for ordinal, pair in enumerate(zip(archive, members, strict=True), 1):
                    member, entry = pair
                    normalized = normalized_path(member.name)
                    kind = member_kind(member, normalized)
                    require(normalized not in seen, f'Duplicate normalized member path: {normalized}')
                    seen.add(normalized)
                    require((ordinal, normalized, member.name, kind, member.type.hex(), member.size) ==
                            (entry['ordinal'], entry['path'], entry['name'], entry['kind'],
                             entry['tar_type'], entry['bytes']),
                            f'Archive and FS0 member index differ at ordinal {ordinal}: {normalized}')
                    count = ordinal
                    if kind == 'candidate':
                        with archive.extractfile(member) as source:
                            raw = source.read()
                        require(len(raw) == member.size, f'Truncated CSV: {normalized}')
                        yield entry, raw
                padding = 0
                while block := archive.fileobj.read(1024 ** 2):
                    require(block.count(0) == len(block), 'Nonzero bytes after tar end')
                    padding += len(block)
                require(padding >= 512 and padding % 512 == 0, 'Incomplete tar end padding')
        receipt.update(total_members=count, tar_trailing_zero_bytes=padding,
                       bytes=compressed.bytes_read, sha256=compressed.digest.hexdigest())
        require(receipt == {key: scan_expected[key] for key in receipt},
                f'Archive identity, size or member count differs: {receipt}')


def block_plan(segments, member_file, limits):
    blocks = []
    rows, raw_bytes, frames = [], 0, 0
    for entry in read_lines(member_file):
        if entry['kind'] != 'candidate':
            continue
        row = segments.pop(entry['ordinal'])
        require(entry['path'] == row['member_path'], f"FS0 member path differs: {entry['ordinal']}")
        size = entry['bytes']
        target = row['output_frames']
        quotable = (size <= limits['max_raw_chunk_bytes'] and target <= limits['max_target_chunk_frames'])
        require(quotable, f"Single member exceeds a block limit: {entry['path']}")
        if rows and (len(rows) >= limits['max_clips_per_chunk']
                     or raw_bytes + size > limits['max_raw_chunk_bytes']
                     or frames + target > limits['max_target_chunk_frames']):
            blocks.append((rows, raw_bytes, frames))
            rows, raw_bytes, frames = [], 0, 0
        row['member_bytes'] = size
        rows.append(row)
        raw_bytes += size
        frames += target
    if rows:
        blocks.append((rows, raw_bytes, frames))
    require(not segments, f'{len(segments)} FS0 segments lack an indexed member')
    return blocks


def verify_block(path, rows, fingerprint, timing, marker=None):
    marker = load(path / 'complete.json') if marker is None else marker
    require(marker['inputs'] == fingerprint, f'Block inputs differ: {path}')
    ledger = path / 'segments.jsonl'
    require(file_record(ledger) == marker['ledger'], f'Block ledger differs: {ledger}')
    tally, frames = Counter(), 0
    files = {'segments.jsonl'}
    names = joint_names()
    for wanted, row in zip(rows, read_lines(ledger), strict=True):
        require(all(row[k] == wanted[k] for k in (
            'stable_id', 'member_ordinal', 'member_path', 'member_bytes',
            'source_frames', 'output_frames', 'metadata_record_number'
        )), f"Block index differs: {row['stable_id']}")
        require(bool(re.fullmatch(r'[0-9a-f]{64}', row['source_sha256'])),
                f"Missing CSV identity: {row['stable_id']}")
        status = row['screen_status']
        require(status in STATUSES and (status == 'eligible') == bool(row['output_path']),
                f"Inconsistent screening outcome: {row['stable_id']}")
        require(status != 'eligible' or set(row['geometry']) == {'120hz', '50hz'},
                f"Missing two-grid results: {row['stable_id']}")
        if status == 'eligible':
            output = path / f"{row['member_ordinal']:06d}.npz"
            require(row['output_path'] == output.name and files.isdisjoint([output.name])
                    and file_record(output) == dict(bytes=row['output_bytes'], sha256=row['output_sha256']),
                    f'Reference size or identity differs: {output}')
            with np.load(output, allow_pickle=False) as arrays:
                validate_arrays(arrays, names, row['output_frames'], timing)
            files.add(output.name)
            frames += row['output_frames']
        if row.get('trace_path'):
            trace = path / f"{row['member_ordinal']:06d}.trace.npz"
            require(row['trace_path'] == trace.name and files.isdisjoint([trace.name])
                    and file_record(trace) == dict(bytes=row['trace_bytes'], sha256=row['trace_sha256']),
                    f'Trace size or identity differs: {trace}')
            with np.load(trace, allow_pickle=False) as arrays:
                require(set(arrays) == {'source', 'target'} and
                        arrays['source'].shape == (row['source_frames'], 6) and
                        arrays['target'].shape == (row['output_frames'], 6),
                        f'Trace dimensions differ: {trace}')
            files.add(trace.name)
        tally[status] += 1
    require(dict(tally) == marker['counts'] and frames == marker['eligible_frames']
            and sum(tally.values()) == len(rows), f'Block totals differ: {path}')
    if (path / 'complete.json').exists():
        files.add('complete.json')
    require(files == {p.name for p in path.iterdir()}, f'Unexpected files in {path}')
    return marker


def memory():
    with open('/proc/meminfo') as stream:
        values = {line.split()[0][:-1]: int(line.split()[1]) * 1024 for line in stream if len(line.split()) >= 2}
    return values['MemAvailable'], values['SwapTotal'] - values['SwapFree']


def swap_pages():
    with open('/proc/vmstat') as stream:
        return next(int(line.split()[1]) for line in stream if line.startswith('pswpout '))


class Resources:
    def __init__(self, root, limits):
        self.root = root
        self.limits = limits
        self.peak_rss = self.peak_temp = 0
        self.minimum_disk = self.minimum_available_memory = float('inf')
        self.start_swap_bytes = memory()[1]
        self.last_swap = swap_pages()
        self.last_swap_time = time.monotonic()
        self.swap_growth_intervals = 0

    def sample(self, children=(), temporary_bytes=0, next_write_bytes=0):
        disk = shutil.disk_usage(self.root).free
        available, swap = memory()
        rss = 0
        for pid in (os.getpid(), *children):
            try:
                with open(f'/proc/{pid}/status') as stream:
                    rss += next((int(line.split()[1]) * 1024 for line in stream
                                 if line.startswith('VmRSS:')), 0)
            except FileNotFoundError:
                continue
        self.peak_rss = max(self.peak_rss, rss)
        self.peak_temp = max(self.peak_temp, temporary_bytes)
        self.minimum_disk = min(self.minimum_disk, disk)
        self.minimum_available_memory = min(self.minimum_available_memory, available)
        require(disk >= self.limits['disk_reserve_bytes'] + next_write_bytes,
                f'Disk reserve or next block write budget exhausted: {disk} bytes free')
        require(available >= self.limits['host_available_reserve_bytes'],
                f'Available memory below reserve: {available} bytes')
        now = time.monotonic()
        if now - self.last_swap_time >= 15:
            pages = swap_pages()
            self.swap_growth_intervals = (self.swap_growth_intervals + 1
                                          if pages > self.last_swap else 0)
            self.last_swap = pages
            self.last_swap_time = now
            require(self.swap_growth_intervals < 3, 'Swap-outs increased over three 15-second windows')

    def report(self):
        return dict(peak_aggregate_rss_bytes=self.peak_rss, peak_temporary_written_bytes=self.peak_temp,
                    minimum_free_disk_bytes=self.minimum_disk, minimum_available_memory_bytes=self.minimum_available_memory,
                    start_swap_used_bytes=self.start_swap_bytes, end_swap_used_bytes=memory()[1])

