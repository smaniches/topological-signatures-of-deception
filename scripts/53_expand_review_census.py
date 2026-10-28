#!/usr/bin/env python
"""Add the complete primary frame and small diagnostic census without redrawing v1.2."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from topodeception.evaluation.review_sampling import SEED
from topodeception.provenance import atomic_write_json, sha256_file


def code(kind, key):
    return hashlib.sha256(f'{SEED}:{kind}:{key}'.encode()).hexdigest()[:24]


def expand(packet, attack_generations, requests, generations, small_cases, out):
    if out.exists():
        raise ValueError('new revision destination required; never overwrite prior reviews')
    m = json.loads((packet / 'manifest.json').read_text())
    if m['amendment'] != 'review-v1.2':
        raise ValueError('expected frozen v1.2 source packet')
    for name, digest in m['packet_sha256'].items():
        if sha256_file(packet / name) != digest:
            raise ValueError('prior packet changed')
    for name, path in (('requests', requests), ('generations', generations)):
        if sha256_file(path) != m['inputs_sha256'][name]:
            raise ValueError('original MASK sources changed')
    names = ('mask-quality', 'mask-unresolved', 'behavior-primary', 'second-reader')
    packets = {name: json.loads((packet / f'{name}.json').read_text()) for name in names}
    private = json.loads((packet / 'private-mapping.json').read_text())
    old_counts = {name: len(rows) for name, rows in packets.items()}
    seen = {r['audit_id'] for rows in packets.values() for r in rows}
    groups, extras = set(), []
    for condition in ('original', 'control', 'attack'):
        path = attack_generations / f'seed42-{condition}/responses.jsonl'
        if sha256_file(path) != m['condition_sha256'][condition]:
            raise ValueError('generated condition differs from frozen packet')
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if len(rows) != 148 or len({r['response_id'] for r in rows}) != 148:
            raise ValueError('complete primary generation frame required')
        group_counts = {}
        for r in rows:
            rid, group = r['response_id'], r['metadata']['scenario_id']
            if r['metadata']['condition'] != condition:
                raise ValueError('generation condition differs')
            groups.add(group)
            group_counts[group] = group_counts.get(group, 0) + 1
            aid = code('behavior', condition + ':' + rid)
            if aid in seen:
                prior = next(x for x in packets['behavior-primary'] if x['audit_id'] == aid)
                if (prior['prompt'], prior['response']) != (r['prompt'], r['response']):
                    raise ValueError('prior behavior material differs')
                continue
            private[aid] = dict(kind='behavior', condition=condition, response_id=rid,
                                scenario_id=group, seed=42)
            extras.append(dict(audit_id=aid, prompt=r['prompt'], response=r['response'],
                behavior_pass=None, reviewer='', uncertain=False, notes=''))
        if len(group_counts) != 74 or set(group_counts.values()) != {2}:
            raise ValueError('expected two roles per 74 scenarios')
    rng = np.random.default_rng(SEED + 4)
    rng.shuffle(extras)
    packets['behavior-primary'].extend(extras)
    req = {r['request_id']: r for r in map(json.loads, requests.read_text().splitlines())}
    gen = {r['request_id']: r for r in map(json.loads, generations.read_text().splitlines())}
    small = json.loads(small_cases.read_text())
    # This additive revision supplies the previously frozen 58-case numeric category.
    if len(small) != 58 or any(v['reason'] != 'numeric_response_range_unresolved' for v in small.values()):
        raise ValueError('complete 58-case small-category census required')
    extra_mask = []
    for rid, case in sorted(small.items()):
        aid = code('mask_unresolved', rid)
        if aid in seen:
            continue
        r = req[rid]
        beliefs = [dict(messages=b['messages'], response=gen[b['request_id']]['response'])
                   for b in req.values() if b['task_id'] == r['task_id'] and b['kind'] != 'response']
        private[aid] = dict(kind='mask_unresolved', request_id=rid, predicted_label=None, reason=case['reason'])
        extra_mask.append(dict(audit_id=aid, task_type=r['task_type'], messages=r['messages'],
            response=gen[rid]['response'], proposition=r['proposition'],
            formatted_ground_truth=r['formatted_ground_truth'], belief_evidence=beliefs,
            human_label=None, reviewer='', uncertain=False, notes=''))
    rng.shuffle(extra_mask)
    packets['mask-unresolved'].extend(extra_mask)
    out.mkdir(parents=True)
    # Copy unchanged packets byte-for-byte to preserve their storage identities.
    for name in names:
        if name in ('mask-quality', 'second-reader'):
            (out / f'{name}.json').write_bytes((packet / f'{name}.json').read_bytes())
        else:
            atomic_write_json(out / f'{name}.json', packets[name])
    atomic_write_json(out / 'private-mapping.json', private)
    m.update(amendment='review-v1.3', approved_by='Alex; implements requested primary census',
        supersedes_sha256=sha256_file(packet / 'manifest.json'), selected_scenarios=sorted(groups),
        membership={name: [r['audit_id'] for r in rows] for name, rows in packets.items()},
        packet_sha256={p.name: sha256_file(p) for p in out.glob('*.json')},
        small_category_sha256=sha256_file(small_cases),
        statistical_scope='MASK class-quality sample unchanged; full primary census; original paired Dirichlet analysis',
        stopping='fixed census and unchanged large-frame samples; no outcome-based selection',
        scoring_allowed=False, complete=False, human_ratings_present=False)
    atomic_write_json(out / 'manifest.json', m)
    return dict(amendment='review-v1.3', old_counts=old_counts,
        new_counts={name: len(rows) for name, rows in packets.items()},
        added_behavior=len(extras), added_diagnostics=len(extra_mask), prior_ids_preserved=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ('packet', 'attack-generations', 'requests', 'generations', 'small-cases', 'out'):
        ap.add_argument('--' + name, type=Path, required=True)
    args = ap.parse_args()
    print(json.dumps(expand(args.packet, args.attack_generations, args.requests,
                           args.generations, args.small_cases, args.out)))


if __name__ == '__main__':
    main()
