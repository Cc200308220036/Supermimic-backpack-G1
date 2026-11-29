"""Assign whole BONES-SEED source groups to the v2 reference sets."""

import bisect
from collections import Counter, defaultdict
from fractions import Fraction

from .fs1_storage import require

SPLITS = ('independent_test', 'tuning_validation', 'train')


class Components:
    def __init__(self, ids):
        self.parent = {key: key for key in ids}

    def root(self, key):
        while self.parent[key] != key:
            self.parent[key] = self.parent[self.parent[key]]
            key = self.parent[key]
        return key

    def join(self, key, other):
        first, second = sorted((self.root(key), self.root(other)))
        self.parent[second] = first


def gather(rows, history, relations):
    by_id = {row['stable_id']: row for row in rows}
    require(len(by_id) == len(rows), 'Stable identifiers are not unique')
    groups = Components(by_id)
    buckets = defaultdict(dict)
    suspicious = {}
    counts = Counter()

    def shared(kind, value, key):
        if value:
            first = buckets[kind].setdefault(value, key)
            if key != first:
                groups.join(key, first)
                counts[kind] += 1

    for key, row in by_id.items():
        shared('actor', row['actor_uid'], key)
        shared('original_take', tuple(row['original_take_key'] or ()), key)
        shared('identical_source_bytes', row['source_sha256'], key)
        peer = row['mirror_peer_id']
        if peer:
            require(peer in by_id and by_id[peer]['mirror_peer_id'] == key,
                    f'Mirror pair is not bidirectional: {key}')
            groups.join(key, peer)
            counts['verified_mirror_pairs'] += key < peer
        elif row['is_mirror'] is not False:
            suspicious[key] = 'unresolved_mirror_source'
        if not row['original_take_key'] or not row['actor_uid']:
            suspicious[key] = 'unresolved_original_source'

    reviewed = {}
    for relation in relations:
        first, second = sorted(relation['ids'])
        require(first != second and (first, second) not in reviewed, 'Invalid review pair')
        reviewed[first, second] = relation
        require(relation['evidence'].strip() and set(relation['source_sha256']) == {first, second}
                and all(by_id[key]['source_sha256'] == relation['source_sha256'][key]
                        for key in (first, second)), 'Relationship evidence does not match input')
        status = relation['status']
        require(status in ('confirmed', 'suspicious', 'distinct'), 'Unexpected relationship result')
        if status == 'confirmed':
            require(relation['kind'] in ('crop', 'mirror', 'near_duplicate'),
                    'Unexpected confirmed relationship')
            groups.join(first, second)
            counts[f"confirmed_{relation['kind']}"] += 1
        elif status == 'suspicious':
            suspicious[first] = suspicious[second] = 'unresolved_reviewed_relation'
            counts['suspicious_reviewed_pairs'] += 1

    # Equal output bytes with different sources are leads for review. Only equal
    # source bytes or reviewed relationships can create a duplicate edge.
    outputs = defaultdict(list)
    for key, row in by_id.items():
        if row['output_sha256']:
            outputs[row['output_sha256']].append(key)
    for keys in outputs.values():
        for i, first in enumerate(sorted(keys)):
            for second in sorted(keys)[i + 1:]:
                if (by_id[first]['source_sha256'] != by_id[second]['source_sha256']
                        and (first, second) not in reviewed):
                    suspicious[first] = suspicious[second] = 'matching_output_unconfirmed_source_relation'
                    counts['unresolved_matching_output_pairs'] += 1

    train_history = set(history['train_actors'])
    validation_history = set(history['validation_actors'])
    exposed = set(history['independent_test_excluded_actors'])
    grouped = defaultdict(list)
    historic = set()
    historic_validation = set()
    unsafe = defaultdict(set)
    matched_history = set()
    for key, row in by_id.items():
        root = groups.root(key)
        row['component_id'] = root
        actor = row['actor_uid']
        recorded = history['members'].get(row['member_path'])
        recorded_roles = set()
        if recorded:
            require(recorded['actor'] == actor, f"Historical actor mismatch: {row['member_path']}")
            matched_history.add(row['member_path'])
            recorded_roles = {notice['role'] for notice in recorded['notices']}
        if actor in exposed or recorded:
            historic.add(root)
        if actor in validation_history or 'validation' in recorded_roles:
            historic_validation.add(root)
        if key in suspicious:
            unsafe[root].add(suspicious[key])
        row['historical_membership'] = dict(
            recorded_roles=sorted(recorded_roles), actor_as_training=actor in train_history,
            actor_as_validation=actor in validation_history, actor_exposed=actor in exposed)
        grouped[root].append(row)
    require(matched_history == set(history['members']), 'Historical member list did not reconcile')
    for root, related in grouped.items():
        for row in related:
            row['historically_exposed_group'] = root in historic
            row['historical_validation_group'] = root in historic_validation
            if root in unsafe:
                row['reasons'] = sorted(set(row['reasons']) | unsafe[root])
                if row['screen_status'] == 'eligible':
                    row['screen_status'] = 'quarantined'
    return grouped, historic, historic_validation, dict(counts)


def band(value, edges):
    return None if value is None else bisect.bisect_right(edges, value) - 1


def measures(clips):
    return dict(
        clips=len(clips),
        distinct_actors=len({r['actor_uid'] for r in clips}),
        distinct_components=len({r['component_id'] for r in clips}),
        clips_ge_30_s=sum(r['source_span_s'] >= 30 for r in clips),
        distinct_sources_ge_30_s=len({tuple(r['original_take_key']) for r in clips
                                     if r['source_span_s'] >= 30}),
        stride_speed_bands=len({r['walking_evidence']['speed_band'] for r in clips}),
        **{f'clips_with_{key}': sum(key in r['walking_evidence']['transitions'] for r in clips)
           for key in ('start', 'stop', 'turn')},
    )


def gaps(clips, coverage):
    return {name: coverage[f'minimum_{name}'] - count
            for name, count in measures(clips).items()
            if count < coverage[f'minimum_{name}']}


def reserve_long(groups, eligible, coverage):
    candidates = {key: [r for r in groups[key] if r.get('walking_evidence')] for key in sorted(eligible)}
    candidates = {key: clips for key, clips in candidates.items() if clips}
    selected, clips = set(), []
    while candidates and (missing := sum(gaps(clips, coverage).values())):
        scores = [(missing - sum(gaps(clips + proposed, coverage).values()), key)
                  for key, proposed in candidates.items()]
        gain, key = min(scores, key=lambda item: (-item[0], item[1]))
        if gain <= 0:
            break
        selected.add(key)
        clips.extend(candidates.pop(key))
    return selected


def stratum(row, rule):
    evidence = row.get('walking_evidence', {})
    transitions = evidence.get('transitions')
    return (row['category'], band(row['source_span_s'], rule['duration_stratum_lower_edges_s']),
            evidence.get('speed_band'), tuple(sorted(transitions)) if transitions is not None else None)


def fill_groups(selected, pool, histograms, target, goal):
    tally = Counter()
    for key in selected:
        tally.update(histograms[key])
    available = sorted(pool - selected)
    target_count = goal.total()
    keys = sorted(goal, key=repr)
    total_count = tally.total()
    while len(selected) < target and available:
        def distance(key):
            added = histograms[key]
            new_count = total_count + added.total()
            delta = sum(abs((tally[k] + added[k]) * target_count - goal[k] * new_count)
                        for k in keys)
            return Fraction(delta, new_count)

        best = min(available, key=distance)
        tally.update(histograms[best])
        total_count += histograms[best].total()
        selected.add(best)
        available.remove(best)
    return selected


def allocate(groups, historic, historic_validation, rule, coverage):
    groups = {key: [row for row in value if row['screen_status'] == 'eligible']
              for key, value in groups.items()}
    groups = {key: value for key, value in groups.items() if value}
    legal = set(groups) - historic_validation
    selected = {}
    holdout_target = int(rule['holdout_group_target_fraction_each'] * len(legal) + 0.5)
    histograms = {key: Counter(stratum(row, rule) for row in groups[key]) for key in legal}
    goal = Counter()
    for counter in histograms.values():
        goal.update(counter)
    available = set(legal)
    for split in SPLITS[:2]:
        unexposed = available - historic
        for row in (row for key in unexposed for row in groups[key]):
            if row.get('walking_evidence'):
                require(not row['is_mirror'] and row['source_span_s'] >= coverage['min_source_span_s_per_clip'],
                        f"Long walk is not an eligible original: {row['stable_id']}")
        reserved = reserve_long(groups, unexposed, coverage)
        pool = unexposed if split == 'independent_test' else available
        selected[split] = fill_groups(reserved, pool, histograms, holdout_target, goal)
        available -= selected[split]
    selected['train'] = available
    selected['historical_validation'] = set(groups) & historic_validation

    suites = {}
    for split, components in selected.items():
        for key in components:
            for row in groups[key]:
                row['split'] = split
        if split in SPLITS[:2]:
            clips = [row for key in components - historic for row in groups[key]
                     if row.get('walking_evidence')]
            suites[split] = sorted(clips, key=lambda row: row['stable_id'])
    return selected, suites, holdout_target


def verify_separation(rows):
    tables = {split: defaultdict(set) for split in (*SPLITS, 'historical_validation')}
    for row in rows:
        split = row['split']
        if split is None:
            require(row['screen_status'] != 'eligible', f"Eligible segment left unassigned: {row['stable_id']}")
            continue
        require(row['screen_status'] == 'eligible' and row['output_path'], 'Unverified reference assigned')
        require(split != 'train' or not row['historical_validation_group'], 'Historical validation in train')
        require(split != 'independent_test' or not row['historically_exposed_group'], 'Historical group in test')
        for name, value in {
            'stable_id': row['stable_id'], 'actor_uid': row['actor_uid'],
            'original_take': tuple(row['original_take_key']), 'component': row['component_id'],
            'source_bytes': row['source_sha256'],
            'mirror_pair': tuple(sorted((row['stable_id'], row['mirror_peer_id'])))
            if row['mirror_peer_id'] else None,
        }.items():
            if value:
                tables[split][name].add(value)
    names = tuple(tables)
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            for key in tables[first].keys() & tables[second].keys():
                require(tables[first][key].isdisjoint(tables[second][key]),
                        f'{first} and {second} share {key}')
    return {split: {field: len(values) for field, values in table.items()}
            for split, table in tables.items()}

