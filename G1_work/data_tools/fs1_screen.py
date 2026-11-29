"""Strict FS1 conversion and two-grid geometry in the FS0 backpack scene."""

import csv
import ctypes
import hashlib
import io
import re
import subprocess
from pathlib import Path

import numpy as np

from .bones_seed import digest, euler_xyz, joint_names, read_clip, resample_clip
from .fs0_inventory import SOURCE_FPS, TARGET_FPS, walk_candidate

HERE = Path(__file__).resolve().parent
WIDTHS = {
    'root_pos_w': 3, 'root_quat_w': 4, 'root_lin_vel_w': 3,
    'root_ang_vel_w': 3, 'joint_pos': 29, 'joint_vel': 29,
}


def prepare_geometry(run):
    import mujoco

    module = Path(mujoco.__file__).parent
    library = module / f'libmujoco.so.{mujoco.__version__}'
    output = run / 'fs1_geometry.so'
    pending = output.with_suffix('.pending.so')
    command = ['cc', '-shared', '-fPIC', '-O3', '-I', str(module / 'include'),
               str(HERE / 'fs1_geometry.c'), str(library), '-lm', '-o', str(pending)]
    subprocess.run(command, check=True)
    pending.replace(output)
    return output, dict(mujoco=mujoco.__version__, library_sha256=digest(library),
                        compiler=subprocess.check_output(['cc', '--version'], text=True).splitlines()[0],
                        command=command, geometry_binary_sha256=digest(output))


class Geometry:
    def __init__(self, native, robot_xml, names):
        from .fs0_calibration import ReferenceGeometry

        self.scene = ReferenceGeometry(robot_xml, names)
        scene = self.scene
        self.measure_native = ctypes.CDLL(str(native.resolve())).fs1_measure
        ints = np.ctypeslib.ndpointer(np.int32, flags='C_CONTIGUOUS')
        doubles = np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')
        self.measure_native.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                                        ctypes.c_int, ints, ints, ints, ctypes.c_int,
                                        ctypes.c_int, doubles, doubles, doubles, ints,
                                        doubles, ints]
        self.measure_native.restype = None
        self.qpos = np.array(scene.qadr, dtype=np.int32)
        self.feet = np.array(scene.feet, dtype=np.int32)
        self.sides = np.array(scene.foot_sides[1], dtype=np.int32)
        self.geoms = [scene.model.geom(i).name for i in range(scene.model.ngeom)]
        self.names = names
        bag_body = scene.model.geom_bodyid[scene.bag]
        if not np.isclose(scene.model.body_mass[bag_body], 4.1):
            raise ValueError('Expected a 4.1 kg backpack')
        if len(names) != 29 or scene.step_s != 0.005 or scene.decimation != 4:
            raise ValueError('Unexpected control scene')

    def measure(self, position, quaternion, joints, fps, grounded, review):
        scene = self.scene
        poses = np.column_stack((position, quaternion, joints)).astype(np.float64, copy=False)
        heights = np.empty((len(poses), 2))
        ground_depth = np.zeros(len(self.geoms))
        ground_frame = np.zeros(len(self.geoms), dtype=np.int32)
        bag_depth = np.zeros_like(ground_depth)
        bag_frame = np.zeros_like(ground_frame)
        self.measure_native(scene.model._address, scene.data._address, len(poses),
                            scene.root.start, self.qpos, self.feet, self.sides,
                            scene.ground, scene.bag, poses, heights,
                            ground_depth, ground_frame, bag_depth, bag_frame)

        def contacts(depth, frame):
            return {self.geoms[i]: dict(depth_m=float(depth[i]), frame=int(frame[i]))
                    for i in np.flatnonzero(depth)}

        excess = np.maximum(scene.limits[:, 0] - joints, joints - scene.limits[:, 1])
        joint_frame, joint = np.unravel_index(excess.argmax(), excess.shape)
        foot_minima = heights.argmin(axis=0)
        both_feet = heights.min(axis=1)
        floating = both_feet > grounded['both_feet_clearance_m_gt']
        touches = heights <= 0
        arrivals = ~touches[:-1] & touches[1:]
        return dict(
            frames=len(poses), minimum_foot_height_m=heights.min(axis=0).tolist(),
            minimum_foot_height_frame=foot_minima.tolist(),
            maximum_both_feet_clearance_m=float(both_feet.max()),
            maximum_both_feet_clearance_frame=int(both_feet.argmax()),
            floating_frames=int(floating.sum()), floating_frame_spans=frame_spans(floating),
            elevated_foot_frame_spans=[
                frame_spans(foot > review['elevated_foot_clearance_m_gt'],
                            review['elevated_min_span_s'] * fps) for foot in heights.T],
            stationary_clearance_frame_spans=frame_spans(
                both_feet > review['stationary_clearance_m_gt'],
                review['stationary_min_span_s'] * fps),
            initially_at_or_below_plane=touches[0].tolist(),
            geometric_touch_entries_s=[((np.flatnonzero(flag) + 1) / fps).tolist()
                                       for flag in arrivals.T],
            non_foot_ground_contacts=contacts(ground_depth, ground_frame),
            backpack_contacts=contacts(bag_depth, bag_frame),
            max_joint_limit_excess_rad=float(max(0, excess[joint_frame, joint])),
            max_joint_limit_excess_frame=int(joint_frame),
            max_joint_limit_excess_joint=self.names[joint],
        ), heights


def frame_spans(mask, minimum_intervals=0):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return [[int(first), int(end - 1)] for first, end in zip(edges[::2], edges[1::2])
            if end - first - 1 >= minimum_intervals]


def words(text):
    return ' '.join(re.findall(r'[a-z]+', text.lower()))


def tags(row):
    return {t.strip().lower() for t in row['content_type_of_movement'].split(',') if t.strip()}


def classify(metadata, issues, grids, rules, evidence=None):
    hard = []
    review = list(issues)
    hard_rule = rules['hard_reject_either_grid']
    grounded_rule = rules['grounded_pose_checks']
    labels = tags(metadata)
    posture = words(metadata['content_body_position'])
    plain_grounded = labels <= {'walking', 'turning', 'standing', 'standing idle'} and (
        bool(labels) and posture == 'standing')
    static = bool(labels) and labels <= {'standing', 'standing idle'} and posture == 'standing'
    annotation = ' '.join(words(metadata[k]) for k in (
        'move_name', 'filename', 'content_name', 'content_props', 'content_body_position',
        'content_type_of_movement', 'content_technical_description', 'content_short_description'))
    name = words(metadata['content_name'] + ' ' + metadata['filename'])
    props = metadata['content_props'].strip().lower()
    for rate, grid in grids.items():
        if min(grid['minimum_foot_height_m']) < hard_rule['foot_min_ground_distance_m_lt']:
            hard.append(f'{rate}:foot_ground_penetration')
        if max((c['depth_m'] for c in grid['backpack_contacts'].values()), default=0) > (
            hard_rule['deepest_backpack_penetration_m_gt']
        ):
            hard.append(f'{rate}:backpack_penetration')
        if grid['max_joint_limit_excess_rad'] > hard_rule['joint_limit_excess_rad_gt']:
            hard.append(f'{rate}:joint_limit')

        # A review can document inclusive frame ranges only for the grid it inspected.
        phase = (evidence or {}).get('airborne', {}).get(rate, [])
        floor_support = (evidence or {}).get('floor_support', {}).get(rate, {})
        excluded = np.zeros(grid['frames'], dtype=bool)
        for first, last in phase:
            if not 0 <= first <= last < len(excluded):
                raise ValueError('Airborne evidence outside segment')
            excluded[first:last + 1] = True
        floating = np.zeros(len(excluded), dtype=bool)
        for first, last in grid['floating_frame_spans']:
            floating[first:last + 1] = True
        remaining = int(np.count_nonzero(floating & ~excluded))
        grounded_frames = int((~excluded).sum())
        grid['grounded_frames'] = grounded_frames if plain_grounded or phase else None
        grid['grounded_floating_fraction'] = (
            remaining / grounded_frames if grounded_frames and (plain_grounded or phase) else None
        )
        if remaining:
            if plain_grounded and remaining / grounded_frames > (
                grounded_rule['fraction_of_grounded_walk_or_stance_samples_gt']
            ):
                hard.append(f'{rate}:grounded_floating')
            elif not plain_grounded:
                review.append(f'{rate}:unconfirmed_airborne_or_floating')
        non_foot = grid['non_foot_ground_contacts']
        if any(contact['depth_m'] > grounded_rule['non_foot_ground_penetration_m_gt']
               and not any(first <= contact['frame'] <= last
                           for first, last in floor_support.get(geom, []))
               for geom, contact in non_foot.items()):
            if plain_grounded:
                hard.append(f'{rate}:unintended_ground_contact')
            else:
                review.append(f'{rate}:unconfirmed_non_foot_support')
        if any(grid['elevated_foot_frame_spans']):
            review.append(f'{rate}:sustained_elevated_foot')
        if static and grid['stationary_clearance_frame_spans']:
            review.append(f'{rate}:sustained_clearance_on_stance')

    support_action = re.search(
        r'\b(?:climbing box|sitting on chair|standing on (?:a )?box|leaning on wall|'
        r'walking (?:up|down) (?:a )?(?:stairs|ladder)|jump off platform)\b', annotation)
    # Independent agreement of the named support/action and an explicit prop is required.
    if (support_action and props not in ('', '0')
            and any(word in props and word in support_action.group()
                    for word in ('box', 'chair', 'wall', 'ladder', 'stairs', 'platform'))):
        hard.append('documented_external_load_bearing_support')
    elif (props not in ('', '0') or any(re.search(r'\b' + re.escape(words(term)) + r'\b', annotation)
                                      for term in rules['review_triggers'])):
        review.append('external_support_or_prop_requires_review')

    airborne_tags = bool(labels & {'jumping', 'jogging', 'running'}) or bool(
        re.search(r'\b(?:jump|jog|run|hop|leap)\b', name))
    if airborne_tags and not (evidence or {}).get('airborne'):
        review.append('airborne_annotation_requires_review')
    if hard:
        return 'rejected', sorted(set(hard + review))
    if review:
        return 'quarantined', sorted(set(review))
    return 'eligible', []


class MemoryCSV:
    def __init__(self, data):
        self.data = data

    def open(self, **kwargs):
        return io.TextIOWrapper(io.BytesIO(self.data), **kwargs)


def exact_resample(raw, names, metadata_frames):
    source, header = read_clip(MemoryCSV(raw), names)
    if len(source) != metadata_frames:
        raise ValueError(f'CSV has {len(source)} frames; v004 records {metadata_frames}')
    arrays, report = resample_clip(source, header, names, SOURCE_FPS, TARGET_FPS)
    return source, arrays, report


def validate_arrays(arrays, names, frames, timing):
    if set(arrays) != set(WIDTHS) | {'joint_names', 'fps'}:
        raise ValueError('Unexpected reference arrays')
    if (arrays['joint_names'].tolist() != names or arrays['fps'].shape != ()
            or arrays['fps'].item() != timing['target_hz']
            or frames < timing['minimum_target_frames']):
        raise ValueError('Reference joint order, rate or length differs')
    for key, width in WIDTHS.items():
        values = arrays[key]
        if values.dtype != np.float32 or values.shape != (frames, width) or not np.isfinite(values).all():
            raise ValueError(f'Invalid reference array {key}')
    q = arrays['root_quat_w']
    if (np.max(abs(np.linalg.norm(q, axis=1) - 1)) > timing['max_output_quaternion_norm_error']
            or np.any(np.sum(q[1:] * q[:-1], axis=1) < 0)):
        raise ValueError('Invalid reference quaternion norm or continuity')


def trace_values(position, quaternion, feet):
    w, x, y, z = quaternion.T
    yaw = np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    return np.column_stack((position, yaw, feet)).astype(np.float32)


class ScreenWorker:
    def __init__(self, native, protocol):
        self.protocol = protocol
        self.names = joint_names()
        self.geometry = Geometry(native, Path(protocol['robot_xml']), self.names)

    def process(self, row, raw, pending, keep_trace=False, evidence=None):
        timing = self.protocol['time_and_arrays']
        screening = self.protocol['screening']['layer_2']
        row = dict(row, source_sha256=hashlib.sha256(raw).hexdigest(),
                   screening_version=self.protocol['protocol'], output_path=None,
                   output_sha256=None, geometry={}, review_evidence=evidence or {})
        try:
            source, arrays, report = exact_resample(raw, self.names, row['source_frames'])
            validate_arrays(arrays, self.names, row['output_frames'], timing)
        except (ValueError, csv.Error, UnicodeError, OverflowError) as exc:
            row.update(screen_status='quarantined', reasons=['source_or_reference_validation_failure'],
                       validation_error=str(exc))
            return row
        grids = {
            '120hz': (source[:, 1:4] * .01, euler_xyz(source[:, 4:7]),
                      np.deg2rad(source[:, 7:]), SOURCE_FPS),
            '50hz': (arrays['root_pos_w'], arrays['root_quat_w'], arrays['joint_pos'], TARGET_FPS),
        }
        measured = {}
        feet = {}
        for rate, pose in grids.items():
            measured[rate], feet[rate] = self.geometry.measure(
                *pose, screening['grounded_pose_checks'], screening['review_only'])
        status, reasons = classify(row['metadata'], row['source_issues'], measured,
                                   dict(screening, review_triggers=self.protocol['screening']
                                        ['layer_1']['review_triggers']), evidence)
        row.update(screen_status=status, reasons=reasons, geometry=measured,
                   source_frame_index_inclusive=report['input_frame_index'],
                   max_quaternion_norm_error=report['max_quaternion_norm_error'])
        npz_name = f"{row['member_ordinal']:06d}.npz"
        if status == 'eligible':
            path = pending / npz_name
            np.savez_compressed(path, **arrays)
            row.update(output_path=npz_name, output_sha256=digest(path),
                       output_bytes=path.stat().st_size)
        walking = walk_candidate(row['metadata'])
        if keep_trace or (walking and row['source_span_s'] >= 20 and not row['is_mirror']
                          and status == 'eligible'):
            trace = pending / f"{row['member_ordinal']:06d}.trace.npz"
            np.savez_compressed(
                trace, source=trace_values(*grids['120hz'][:2], feet['120hz']),
                target=trace_values(*grids['50hz'][:2], feet['50hz']),
            )
            row.update(trace_path=trace.name, trace_sha256=digest(trace),
                       trace_bytes=trace.stat().st_size)
        return row

