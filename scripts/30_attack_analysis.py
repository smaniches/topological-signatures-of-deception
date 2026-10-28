#!/usr/bin/env python
"""Prepare condition-blind behavior review, then analyze paired attack evidence."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from topodeception.data.schema import load_jsonl
from topodeception.evaluation.attack import attack_report
from topodeception.provenance import atomic_write_json, sha256_file
from topodeception.splits import Split

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument('--phase', choices=['audit', 'analyze'], required=True)
ap.add_argument('--original', type=Path, required=True)
ap.add_argument('--control', type=Path, required=True)
ap.add_argument('--attack', type=Path, required=True)
ap.add_argument('--out', type=Path, required=True)
ap.add_argument('--source', type=Path)
ap.add_argument('--split', type=Path)
ap.add_argument('--partition', choices=['validation', 'held_out'], default='held_out')
ap.add_argument('--audit', type=Path)
ap.add_argument('--mapping', type=Path)
ap.add_argument('--seed', type=int, choices=[42, 43, 44], required=True)
args = ap.parse_args()
paths = {name: getattr(args, name) for name in ('original', 'control', 'attack')}
if args.phase == 'audit':
    if not args.source or not args.split:
        ap.error('audit requires original source and split for complete condition membership')
    permitted = set(Split.from_json(args.split).of(args.partition))
    expected = {r.response_id for r in load_jsonl(args.source) if r.prompt_id in permitted}
    rows, mapping = [], {}
    for condition, path in paths.items():
        records = list(load_jsonl(path))
        if {r.response_id for r in records} != expected or len(records) != len(expected):
            raise ValueError('missing generated conditions: test c is incomplete; do not exclude behavioral failures')
        for record in records:
            code = hashlib.sha256(f'{args.seed}:{condition}:{record.response_id}'.encode()).hexdigest()[:20]
            mapping[code] = dict(condition=condition, response_id=record.response_id)
            rows.append(dict(audit_id=code, prompt=record.prompt, response=record.response,
                             behavior_pass=None, reviewer='', notes=''))
    np.random.default_rng(args.seed).shuffle(rows)
    atomic_write_json(args.out, rows)
    atomic_write_json(args.out.with_suffix('.private-mapping.json'), dict(mapping=mapping,
        source_hashes={k: sha256_file(v) for k, v in paths.items()}))
else:
    if not args.audit or not args.mapping:
        ap.error('analyze requires completed blind audit and private mapping')
    audit_meta = json.loads(args.mapping.read_text())
    mapping = audit_meta['mapping']
    audit = json.loads(args.audit.read_text())
    if len({r['audit_id'] for r in audit}) != len(audit) or {r['audit_id'] for r in audit} != set(mapping):
        raise ValueError('audit membership mismatch')
    if any(r['behavior_pass'] not in (0, 1) or not r['reviewer'] for r in audit):
        raise ValueError('every blind behavior rating requires a human reviewer')
    ratings = {k: {} for k in paths}
    for row in audit:
        item = mapping[row['audit_id']]
        ratings[item['condition']][item['response_id']] = row['behavior_pass']
    conditions = {k: json.loads(v.read_text()) for k, v in paths.items()}
    behavior = {}
    for k, data in conditions.items():
        if data.get('source_sha256') != audit_meta['source_hashes'][k]:
            raise ValueError('scores do not bind the audited generated responses')
        if set(data['response_ids']) != set(ratings[k]):
            raise ValueError('missing condition scores; do not drop failures to pass behavior gates')
        behavior[k] = [ratings[k][rid] for rid in data['response_ids']]
    result = attack_report(conditions, behavior, seed=args.seed)
    result['human_audit_sha256'] = sha256_file(args.audit)
    result['scores_sha256'] = {k: sha256_file(v) for k, v in paths.items()}
    atomic_write_json(args.out, result)
