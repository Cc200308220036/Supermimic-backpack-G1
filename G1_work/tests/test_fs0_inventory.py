import csv
import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path

from data_tools.fs0_inventory import META_FIELDS, read_lines, reconcile, scan_archive


class InventoryTests(unittest.TestCase):
    def test_stream_and_join_track_both_denominators(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            archive = root / 'fixture.tar.gz'
            metadata = root / 'fixture.csv'
            prefix = 'g1/csv/240101/'
            rows = [
                ('./' + prefix + 'ok.csv', tarfile.REGTYPE),
                (prefix + 'ok_M.csv', tarfile.REGTYPE),
                (prefix + 'dup.csv', tarfile.REGTYPE),
                (prefix + '/dup.csv', tarfile.REGTYPE),
                (prefix + 'meta_dup.csv', tarfile.REGTYPE),
                (prefix + 'archive_only.csv', tarfile.REGTYPE),
                ('/' + prefix + 'absolute.csv', tarfile.REGTYPE),
                ('g1/csv/../escape.csv', tarfile.REGTYPE),
                (prefix + 'link.csv', tarfile.SYMTYPE),
                (prefix + 'hard.csv', tarfile.LNKTYPE),
                (prefix.rstrip('/'), tarfile.DIRTYPE),
            ]
            with tarfile.open(archive, 'w:gz') as stream:
                for path, kind in rows:
                    member = tarfile.TarInfo(path)
                    member.type = kind
                    if kind == tarfile.REGTYPE:
                        member.size = 3
                        stream.addfile(member, io.BytesIO(b'csv'))
                    else:
                        member.linkname = 'ok.csv' if kind in (tarfile.LNKTYPE, tarfile.SYMTYPE) else ''
                        stream.addfile(member)

            with metadata.open('w', newline='') as stream:
                writer = csv.DictWriter(stream, META_FIELDS)
                writer.writeheader()
                for path in ('ok.csv', 'ok_M.csv', 'dup.csv', 'meta_dup.csv', 'meta_dup.csv', 'absent.csv', '../bad.csv'):
                    writer.writerow(dict(move_g1_path=prefix + path, move_duration_frames=2401,
                                         is_mirror='True' if path == 'ok_M.csv' else 'False',
                                         take_actor='A001', actor_uid='A001', take_org_name='raw',
                                         take_name='published', take_date='240101', take_day_part='_1',
                                         content_props=0, content_horizontal_move=1,
                                         content_type_of_movement='walking, turning'))
            stats = scan_archive(archive, root / 'archive_members.jsonl')
            self.assertEqual(stats['kinds'], {'candidate': 6, 'unsafe_path': 2, 'non_regular': 2, 'directory': 1})
            self.assertEqual(stats['bytes'], archive.stat().st_size)
            (root / 'archive_scan.json').write_text(json.dumps(stats))
            result = reconcile(root, metadata, 'fixture')
            counts = result['counts']
            join = result['join']
            self.assertEqual(counts['metadata_records'], 7)
            self.assertEqual(join['unique_matches'], 2)
            self.assertEqual(join['ambiguous_archive_members'], 3)
            self.assertEqual(join['ambiguous_metadata_records'], 3)
            self.assertEqual(join['archive_members_without_metadata'], 1)
            self.assertEqual(join['metadata_records_without_archive'], 1)
            self.assertEqual(counts['duplicate_archive_path'], 1)
            self.assertEqual(counts['duplicate_metadata_path'], 1)
            self.assertEqual(counts['invalid_metadata_path'], 1)
            self.assertEqual(counts['excluded_archive_member'], 4)
            self.assertEqual(counts['records_with_confirmed_mirror_peer'], 2)
            self.assertEqual(result['durations']['estimated_frames_50hz'], 2002)
            self.assertEqual(result['long_candidates'][20]['metadata_walk_originals'], 1)
            self.assertEqual(len(list(read_lines(root / 'exceptions.jsonl'))), 11)
            self.assertIsNone(result['content_near_duplicate_rate'])

    def test_truncated_gzip_cannot_publish_completed_scan(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            archive = root / 'bad.tar.gz'
            with tarfile.open(archive, 'w:gz'):
                pass
            archive.write_bytes(archive.read_bytes()[:-5])
            with self.assertRaises(EOFError):
                scan_archive(archive, root / 'members.jsonl')


if __name__ == '__main__':
    unittest.main()
