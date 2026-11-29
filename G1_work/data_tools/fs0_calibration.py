"""Compare existing P3/P9 source clips and their 50 Hz reference on the CPU."""

import argparse
import json
import tempfile
import time
from pathlib import Path

import mujoco as mj
import numpy as np
from mjlab.scene import Scene

from data_tools.bones_seed import PROFILE, convert_clip, digest, euler_xyz, joint_names, read_clip
from data_tools.fs0_inventory import SOURCE_FPS, TARGET_FPS
from data_tools.review_bones import BAG_GEOM
from training.backpack_task import backpack_env_cfg

P3 = 'runs/p3-official-20261124/review.json'
P9 = 'runs/p9-data-20261125/review.json'
SAMPLES = (
    (P3, 'walk_180_R_001__A084', 'normal_walk'),
    (P3, 'walk_ff_stop_180_R_001__A021', 'stop'),
    (P3, 'idle_right_to_idle_R_002__A069', 'stand'),
    (P9, 'turn_walk_090_L_004__A021', 'turn'),
    (P9, 'walk_ff_180_R_fast_004__A417', 'fast_walk'),
    (P9, 'walk_ff_loop_180_001__A022', 'long_walk'),
    (P9, 'walk_ff_loop_180_001__A021', 'rejected_ground_penetration'),
    (P3, 'idle_hands_on_back_start_R_004__A062', 'rejected_backpack_penetration'),
)


class ReferenceGeometry:
    def __init__(self, xml, names):
        cfg = backpack_env_cfg(xml)
        model = Scene(cfg.scene, device='cpu').compile()
        cfg.sim.mujoco.apply(model)
        self.model = model
        self.data = mj.MjData(model)
        self.step_s = model.opt.timestep
        self.decimation = cfg.decimation
        pelvis = model.body('robot/pelvis').id
        root_joint = model.body_jntadr[pelvis]
        if model.jnt_type[root_joint] != mj.mjtJoint.mjJNT_FREE:
            raise ValueError('Expected pelvis free joint')
        start = int(model.jnt_qposadr[root_joint])
        self.root = slice(start, start + 7)
        joints = [model.joint('robot/' + name).id for name in names]
        self.qadr = model.jnt_qposadr[joints]
        self.limits = model.jnt_range[joints]
        self.feet = [g for g in range(model.ngeom)
                     if model.geom(g).name.startswith(('robot/left_foot', 'robot/right_foot'))
                     and model.geom_type[g] == mj.mjtGeom.mjGEOM_CAPSULE]
        if len(self.feet) != 14:
            raise ValueError('Expected fourteen foot capsules')
        self.foot_sides = [np.array([model.geom(g).name.startswith('robot/' + side) for g in self.feet])
                           for side in ('left', 'right')]
        self.ground = next(g for g in range(model.ngeom) if model.geom_type[g] == mj.mjtGeom.mjGEOM_PLANE)
        self.bag = model.geom(BAG_GEOM).id
        self.radius = model.geom_size[self.feet, 0]
        self.half_length = model.geom_size[self.feet, 1]

    def measure(self, position, quaternion, joints, fps, clearance):
        model, data = self.model, self.data
        feet = np.empty((len(joints), 2))
        penetrations = {}
        bag_penetrations = {}
        for i, (pos, quat, angles) in enumerate(zip(position, quaternion, joints, strict=True)):
            data.qpos[self.root] = np.concatenate((pos, quat))
            data.qpos[self.qadr] = angles
            mj.mj_fwdPosition(model, data)
            normal = data.geom_xmat[self.ground].reshape(3, 3)[:, 2]
            centers = (data.geom_xpos[self.feet] - data.geom_xpos[self.ground]) @ normal
            axes = data.geom_xmat[self.feet].reshape(-1, 3, 3)[:, :, 2] @ normal
            bottom = centers - abs(axes) * self.half_length - self.radius
            feet[i] = [bottom[side].min() for side in self.foot_sides]
            for contact in data.contact:
                a, b, distance = contact.geom1, contact.geom2, contact.dist
                if distance >= 0:
                    continue
                if self.ground in (a, b):
                    other = b if a == self.ground else a
                    if other not in self.feet:
                        name = model.geom(other).name
                        penetrations[name] = max(penetrations.get(name, 0), -distance)
                if self.bag in (a, b):
                    name = model.geom(b if a == self.bag else a).name
                    bag_penetrations[name] = max(bag_penetrations.get(name, 0), -distance)
        touches = feet <= 0
        # Initial overlap, if present, is reported separately from entry events.
        arrivals = (~touches[:-1]) & touches[1:]
        return dict(minimum_foot_height_m=feet.min(axis=0).tolist(),
                    both_feet_clearance_fraction=float(np.mean(feet.min(axis=1) > clearance)),
                    initially_at_or_below_plane=touches[0].tolist(),
                    geometric_touch_entries_s=[((np.flatnonzero(flag) + 1) / fps).tolist() for flag in arrivals.T],
                    non_foot_ground_penetrations_m=penetrations,
                    backpack_penetrations_m=bag_penetrations,
                    max_joint_limit_excess_rad=float(max(0, np.maximum(
                        self.limits[:, 0] - joints, joints - self.limits[:, 1]).max())))


def polyline_travel(position):
    return float(np.linalg.norm(np.diff(position[:, :2], axis=0), axis=1).sum())


def symmetric_event_gap(a, b):
    if not a or not b:
        return None
    return float(max(max(min(abs(x - y) for y in b) for x in a),
                     max(min(abs(x - y) for y in a) for x in b)))


def analyze_sample(row, raw, out, geometry, names, clearance):
    member = row['member']
    source = raw / member
    checksum = digest(source)
    if checksum != row['source_sha256']:
        raise ValueError(f'Source differs from the P3/P9 record: {source}')
    data, _ = read_clip(source, names)
    converted, report = convert_clip(source, names, SOURCE_FPS, TARGET_FPS, row['metadata_frames'])
    npz = out / (row['clip_id'] + '.npz')
    with npz.open('xb') as stream:
        np.savez_compressed(stream, **converted)

    pos_120 = data[:, 1:4] * 0.01
    quat_120 = euler_xyz(data[:, 4:7])
    joint_120 = np.deg2rad(data[:, 7:])
    joint_speed_120 = float(np.abs(np.gradient(joint_120, 1 / SOURCE_FPS, axis=0)).max())
    pos_50 = converted['root_pos_w']
    times_120 = np.arange(len(data)) / SOURCE_FPS
    times_50 = np.arange(len(pos_50)) / TARGET_FPS
    covered = times_120 <= times_50[-1] + 1e-12
    reconstructed = np.column_stack([np.interp(times_120[covered], times_50, axis) for axis in pos_50.T])
    chord_error = np.linalg.norm(reconstructed - pos_120[covered], axis=1)

    source_geometry = geometry.measure(pos_120, quat_120, joint_120, SOURCE_FPS, clearance)
    target_geometry = geometry.measure(pos_50, converted['root_quat_w'], converted['joint_pos'],
                                       TARGET_FPS, clearance)
    source_events = source_geometry['geometric_touch_entries_s']
    target_events = target_geometry['geometric_touch_entries_s']
    matched_gaps = [symmetric_event_gap([x for x in a if x <= times_50[-1]], b)
                    for a, b in zip(source_events, target_events, strict=True)]
    count_delta = len(data) - row['metadata_frames']
    return dict(
        clip_id=row['clip_id'], member=member, raw_file=str(source), raw_bytes=source.stat().st_size,
        raw_sha256=checksum, npz=str(npz.relative_to(out.parent)), npz_bytes=npz.stat().st_size,
        npz_sha256=digest(npz), category=row['category'], historical_status=row['status'],
        historical_reasons=row['reasons'], metadata_frames=row['metadata_frames'],
        raw_csv_check=dict(frames=len(data), metadata_frame_delta=count_delta,
                           exact_metadata_frame_match=count_delta == 0, source_sha256=checksum),
        input_frame_index=report['input_frame_index'], source_span_s=float(times_120[-1]),
        target_span_s=float(times_50[-1]), omitted_source_tail_s=float(times_120[-1] - times_50[-1]),
        target_frames=len(pos_50), target_closed_loop_control_s=len(pos_50) / TARGET_FPS,
        root=dict(source_xy_travel_m=polyline_travel(pos_120), target_xy_travel_m=polyline_travel(pos_50),
                  endpoint_delta_xyz_m=(pos_50[-1] - pos_120[-1]).tolist(),
                  reconstructed_xyz_error_mean_m=float(chord_error.mean()),
                  reconstructed_xyz_error_max_m=float(chord_error.max())),
        joint_peak_source_rad_s=joint_speed_120, joint_peak_target_rad_s=report['peak_joint_speed_rad_s'],
        target_max_quaternion_norm_error=report['max_quaternion_norm_error'],
        source_geometry=source_geometry, target_geometry=target_geometry,
        geometric_touch_symmetric_nearest_event_gap_s=matched_gaps,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    start = time.monotonic()
    profile = json.loads(PROFILE.read_text())
    raw = Path('data/raw/bones_seed') / profile['revision']
    records = {path: {row['clip_id']: row for row in json.loads(Path(path).read_text())['clips']}
               for path in (P3, P9)}
    names = joint_names()
    geometry = ReferenceGeometry(Path('../g1_backpack_mjlab/xmls/g1.xml'), names)
    out = args.run / 'samples'
    if out.exists():
        raise FileExistsError(out)
    chosen = [(records[history][clip_id], reason, history) for history, clip_id, reason in SAMPLES]
    with tempfile.TemporaryDirectory(dir=args.run) as temp:
        pending = Path(temp) / 'samples'
        pending.mkdir()
        clips = []
        for row, reason, history in chosen:
            clip = analyze_sample(row, raw, pending, geometry, names,
                                  profile['kinematic_review']['both_feet_clearance_m'])
            clips.append(dict(**clip, selection=reason, historical_review=history))
        pending.rename(out)
    result = dict(source_hz=SOURCE_FPS, target_hz=TARGET_FPS, physics_step_s=geometry.step_s,
                  decimation=geometry.decimation, geometry='CPU forward position and collision queries; no integration',
                  geometric_touch_plane_threshold_m=0.0, sides=['left', 'right'],
                  elapsed_s=time.monotonic() - start, clips=clips)
    with (args.run / 'calibration.json').open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(f'{len(clips)} clips in {result["elapsed_s"]:.3f} s')


if __name__ == '__main__':
    main()
