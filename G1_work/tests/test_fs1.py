import gzip
import io
import tarfile
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np

from data_tools.bones_seed import ROOT_COLUMNS, digest, joint_names, put_json
from data_tools.fs0_inventory import write_line
from data_tools.fs1_screen import classify, exact_resample, validate_arrays
from data_tools.fs1_split import allocate, gather, verify_separation
from data_tools.fs1_storage import archive_records, file_record, load, verify_block


class Fs1Test(unittest.TestCase):
    def setUp(self):
        self.protocol = load('configs/data/bones_seed_fs0_v2.json')
        self.timing = self.protocol['time_and_arrays']
        self.screening = dict(self.protocol['screening']['layer_2'],
                              review_triggers=self.protocol['screening']['layer_1']['review_triggers'])
        self.coverage = load('configs/eval/bones_seed_fs0_v2.json')['new_natural_long_walk']['coverage_per_suite']
        self.names = joint_names()
        self.raw = self.clip()

    def clip(self, count=13):
        header = ROOT_COLUMNS + [name + '_dof' for name in self.names]
        header.reverse()
        lines = [','.join(header)]
        for frame in range(count):
            values = [frame, frame * 2, frame * 3, 80, 0, 0, (177 + frame + 180) % 360 - 180]
            values.extend(range(29))
            lines.append(','.join(map(str, reversed(values))))
        return ('\n'.join(lines) + '\n').encode()

    def test_exact_frame_count_mapping_and_quaternions(self):
        with self.assertRaisesRegex(ValueError, 'v004 records 14'):
            exact_resample(self.raw, self.names, 14)
        with self.assertRaisesRegex(ValueError, 'v004 records 12'):
            exact_resample(self.raw, self.names, 12)
        source, arrays, report = exact_resample(self.raw, self.names, 13)
        self.assertEqual(report['output_frames'], 6)
        self.assertEqual(report['input_frame_index'], [0, 12])
        np.testing.assert_array_equal(source[0, 7:], np.arange(29))
        np.testing.assert_allclose(arrays['joint_pos'][0], np.deg2rad(np.arange(29)), atol=1e-7)
        validate_arrays(arrays, self.names, 6, self.timing)
        invalid = deepcopy(arrays)
        invalid['root_quat_w'][3] *= -1
        with self.assertRaisesRegex(ValueError, 'quaternion'):
            validate_arrays(invalid, self.names, 6, self.timing)
        invalid = deepcopy(arrays)
        invalid['root_quat_w'][3] *= 1.0001
        with self.assertRaisesRegex(ValueError, 'quaternion'):
            validate_arrays(invalid, self.names, 6, self.timing)
        invalid = deepcopy(arrays)
        invalid['joint_names'] = invalid['joint_names'][::-1]
        with self.assertRaisesRegex(ValueError, 'joint order'):
            validate_arrays(invalid, self.names, 6, self.timing)
        first = self.raw.splitlines()
        first[0] = first[0].replace(b'Frame', b'Unknown')
        with self.assertRaisesRegex(ValueError, '36 unique'):
            exact_resample(b'\n'.join(first), self.names, 13)

    def grid(self):
        return dict(frames=100, minimum_foot_height_m=[-.002, .003], backpack_contacts={},
                    max_joint_limit_excess_rad=0, floating_frame_spans=[],
                    non_foot_ground_contacts={}, elevated_foot_frame_spans=[[], []],
                    stationary_clearance_frame_spans=[])

    def metadata(self, movement='walking', posture='standing', name='walk', props='0'):
        return dict(content_type_of_movement=movement, content_body_position=posture,
                    content_props=props, move_name=name, filename=name, content_name=name,
                    content_technical_description='', content_short_description='')

    def test_each_grid_hard_rejects(self):
        for rate in ('120hz', '50hz'):
            for key, value, reason in (
                ('minimum_foot_height_m', [-.03501, 0], 'foot_ground_penetration'),
                ('backpack_contacts', {'link': {'depth_m': .02001, 'frame': 2}}, 'backpack_penetration'),
                ('max_joint_limit_excess_rad', .05001, 'joint_limit')):
                with self.subTest(rate=rate, reason=reason):
                    grids = {r: self.grid() for r in ('120hz', '50hz')}
                    grids[rate][key] = value
                    self.assertEqual(classify(self.metadata(), [], grids, self.screening),
                                     ('rejected', [f'{rate}:{reason}']))

    def test_phase_and_support_require_evidence(self):
        grids = {rate: self.grid() for rate in ('120hz', '50hz')}
        grids['120hz']['floating_frame_spans'] = [[20, 40]]
        jump = self.metadata('jumping', name='vertical jump')
        self.assertEqual(classify(jump, [], grids, self.screening)[0], 'quarantined')
        result = classify(jump, [], grids, self.screening, {'airborne': {'120hz': [[20, 40]]}})
        self.assertEqual(result, ('eligible', []))
        metadata = self.metadata(name='walk around box', props='box')
        self.assertEqual(classify(metadata, [], {'50hz': self.grid()}, self.screening)[0], 'quarantined')
        stand = self.grid()
        stand['non_foot_ground_contacts']['hand'] = {'depth_m': .001, 'frame': 15}
        floor = self.metadata('transition', 'on all fours')
        self.assertEqual(classify(floor, [], {'50hz': stand}, self.screening)[0], 'quarantined')

    def write_archive(self, path, entries):
        with tarfile.open(path, mode='w:gz') as archive:
            for member in entries:
                archive.addfile(member, io.BytesIO(self.raw) if member.isreg() else None)
        source = gzip.decompress(path.read_bytes())
        actual = dict(total_members=len(entries), bytes=path.stat().st_size, sha256=digest(path),
                      tar_trailing_zero_bytes=len(source) - sum(
                          512 + (entry.size + 511) // 512 * 512 for entry in entries) - 512)
        rows = [dict(ordinal=i, name=entry.name, path=entry.name, bytes=entry.size,
                     tar_type=entry.type.hex(), kind='candidate') for i, entry in enumerate(entries, 1)]
        return rows, actual

    def test_archive_trailer_unsafe_paths_links_and_duplicates(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'sample.tar.gz'
            good = tarfile.TarInfo('g1/csv/date/a.csv')
            good.size = len(self.raw)
            index, expected = self.write_archive(path, [good])
            receipt = {}
            self.assertEqual(list(archive_records(path, index, expected, receipt)), [(index[0], self.raw)])
            self.assertEqual(receipt, expected)
            path.write_bytes(path.read_bytes()[:-4])
            with self.assertRaises((EOFError, ValueError, tarfile.ReadError)):
                list(archive_records(path, index, expected, {}))
            for type_, name in (
                (tarfile.SYMTYPE, 'g1/csv/date/link.csv'),
                (tarfile.LNKTYPE, 'g1/csv/date/link.csv'),
                (tarfile.REGTYPE, 'g1/csv/../../outside.csv'),
                (tarfile.REGTYPE, '/outside.csv'),
                (tarfile.REGTYPE, good.name),
            ):
                bad = tarfile.TarInfo(name)
                bad.type = type_
                bad.linkname = good.name
                if bad.isreg():
                    bad.size = len(self.raw)
                index, expected = self.write_archive(path, [good, bad])
                with self.subTest(name=name, type=type_), self.assertRaises(ValueError):
                    list(archive_records(path, index, expected, {}))

    def test_reopen_block_detects_content_and_input_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            block = Path(directory)
            _, arrays, _ = exact_resample(self.raw, self.names, 13)
            path = block / '000001.npz'
            np.savez_compressed(path, **arrays)
            row = dict(stable_id='revision:g1/csv/date/a.csv', member_path='g1/csv/date/a.csv',
                       member_ordinal=1, member_bytes=len(self.raw), source_frames=13,
                       output_frames=6, metadata_record_number=2, output_path=path.name,
                       source_sha256='a' * 64, output_bytes=path.stat().st_size, output_sha256=digest(path),
                       geometry={'120hz': {}, '50hz': {}}, screen_status='eligible')
            ledger = block / 'segments.jsonl'
            with ledger.open('w') as stream:
                write_line(stream, row)
            fingerprint = {'data': 'v2', 'archive': 'source'}
            marker = dict(inputs=fingerprint, counts={'eligible': 1}, eligible_frames=6,
                          ledger=file_record(ledger))
            put_json(block / 'complete.json', marker)
            self.assertEqual(verify_block(block, [row], fingerprint, self.timing), marker)
            with self.assertRaisesRegex(ValueError, 'inputs differ'):
                verify_block(block, [row], {'data': 'v1'}, self.timing)
            path.write_bytes(path.read_bytes()[:-3] + b'123')
            with self.assertRaisesRegex(ValueError, 'Reference size or identity'):
                verify_block(block, [row], fingerprint, self.timing)

    def row(self, key, actor, digest_key, peer=None, mirror=False):
        return dict(stable_id=key, actor_uid=actor, original_take_key=[actor, '230101', '_1', key],
                    source_sha256=digest_key, mirror_peer_id=peer, member_path=f'g1/csv/date/{key}.csv',
                    output_sha256='output-' + key, is_mirror=mirror, screen_status='eligible',
                    reasons=[], split=None, category='Basic Locomotion Neutral', source_span_s=30,
                    output_path='output-' + key)

    def test_group_history_and_split_stable_with_input_order(self):
        rows = [self.row('a', 'A022', 'p', 'b'), self.row('b', 'A022', 'q', 'a', True),
                self.row('c', 'A050', 'q'), self.row('d', 'A051', 'r')]
        for i in range(30):
            row = self.row(f'z{i:02d}', f'A{i + 100}', f'z{i:02d}')
            row['walking_evidence'] = dict(speed_band=i % 2, transitions={'start': {}, 'stop': {}, 'turn': {}})
            rows.append(row)
        history = dict(train_actors=['A051'], validation_actors=['A022'],
                       independent_test_excluded_actors=['A022', 'A051'], members={})
        relation = dict(ids=['z00', 'z01'], kind='crop', status='confirmed', evidence='fixture',
                        source_sha256={'z00': 'z00', 'z01': 'z01'})
        suspected = dict(ids=['z02', 'z03'], kind='near_duplicate', status='suspicious', evidence='fixture',
                         source_sha256={'z02': 'z02', 'z03': 'z03'})
        results = []
        for sequence in (rows, rows[::-1]):
            data = deepcopy(sequence)
            groups, exposed, historical_validation, _ = gather(data, history, [relation, suspected])
            self.assertEqual({r['stable_id'] for r in groups['a']}, {'a', 'b', 'c'})
            self.assertEqual(historical_validation, {'a'})
            self.assertEqual(exposed, {'a', 'd'})
            self.assertEqual({r['stable_id'] for r in groups['z00']}, {'z00', 'z01'})
            self.assertEqual([r['screen_status'] for k in ('z02', 'z03') for r in groups[k]],
                             ['quarantined', 'quarantined'])
            split, _, _ = allocate(groups, exposed, historical_validation,
                                   self.protocol['split'], self.coverage)
            self.assertTrue({'a', 'd'}.isdisjoint(split['independent_test']))
            self.assertNotIn('a', split['train'])
            verify_separation(data)
            results.append(split)
        self.assertEqual(results[0], results[1])


if __name__ == '__main__':
    unittest.main()

