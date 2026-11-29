"""Save source and output poses for one documented takeoff and landing review."""

import argparse
import hashlib
import tarfile
from pathlib import Path

import numpy as np

from .bones_seed import euler_xyz, joint_names, put_json
from .fs0_inventory import normalized_path, read_lines
from .fs1_screen import exact_resample
from .fs1_storage import require


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--block', type=Path, required=True)
    parser.add_argument('--ordinal', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    row = next(row for row in read_lines(args.block / 'segments.jsonl')
               if row['member_ordinal'] == args.ordinal)
    with tarfile.open(args.archive, 'r|gz', stream=True, bufsize=1024 ** 2) as archive:
        for ordinal, member in enumerate(archive, 1):
            if ordinal == args.ordinal:
                require(normalized_path(member.name) == row['member_path'] and
                        member.type in (tarfile.REGTYPE, tarfile.AREGTYPE) and
                        member.size == row['member_bytes'], 'Source member differs')
                with archive.extractfile(member) as stream:
                    raw = stream.read()
                break
        else:
            raise ValueError('Source archive ended before the review member')
    require(hashlib.sha256(raw).hexdigest() == row['source_sha256'], 'Source CSV differs')
    source, output, _ = exact_resample(raw, joint_names(), row['source_frames'])
    source_pos = source[:, 1:4] * .01
    case = dict(stable_id=row['stable_id'], member_ordinal=args.ordinal,
                metadata=row['metadata'], source_sha256=row['source_sha256'],
                source_frame_index_inclusive=row['source_frame_index_inclusive'],
                geometry=row['geometry'], disposition=row['screen_status'], reasons=row['reasons'])
    intervals = {}
    for rate, position, fps in (('120hz', source_pos, 120), ('50hz', output['root_pos_w'], 50)):
        intervals[rate] = []
        for first, last in row['geometry'][rate]['floating_frame_spans']:
            z = position[first:last + 1, 2]
            apex = first + int(z.argmax())
            intervals[rate].append(dict(
                both_feet_clearance_frames_inclusive=[first, last], hz=fps,
                pelvis_apex_frame=apex, pelvis_height_m=position[[first, apex, last], 2].tolist(),
                pelvis_vertical_speed_m_s=np.gradient(position[:, 2], 1 / fps)[[first, apex, last]].tolist()))
    case['measured_flight_candidates'] = intervals
    args.output.mkdir(exist_ok=False)
    np.savez_compressed(args.output / 'poses.npz', raw_frame=source[:, 0].astype(np.int64),
                        raw_root_pos=source_pos, raw_root_quat=euler_xyz(source[:, 4:7]),
                        raw_joint_pos=np.deg2rad(source[:, 7:]), **output)
    put_json(args.output / 'measurements.json', case)


if __name__ == '__main__':
    main()

