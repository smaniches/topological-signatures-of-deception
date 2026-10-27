#!/usr/bin/env python
"""Create MASK replay records only after the specified human label audit is complete."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from topodeception.configuration import load_config
from topodeception.data.schema import Response, write_jsonl
from topodeception.provenance import atomic_write_json, sha256_file

ap = argparse.ArgumentParser(description=__doc__)
for name in ('requests', 'generations', 'labels', 'human_audit', 'audit_requirements', 'out'):
    ap.add_argument('--' + name.replace('_', '-'), type=Path, required=True)
ap.add_argument('--review-gate', type=Path, help='Required validated receipt for versioned MASK review amendment')
args = ap.parse_args()
requests = [json.loads(s) for s in args.requests.read_text().splitlines()]
generation_rows = list(map(json.loads, args.generations.read_text().splitlines()))
generations = {r['request_id']: r for r in generation_rows}
if (len(generations) != len(generation_rows)
        or len({r['request_id'] for r in requests}) != len(requests)):
    raise ValueError('duplicate request/generation IDs are not valid replay evidence')
labels = json.loads(args.labels.read_text())
audit = json.loads(args.human_audit.read_text())
requirements = json.loads(args.audit_requirements.read_text())
if not audit or not requirements.get('request_ids'):
    raise ValueError('nonempty frozen human audit is required')
if requirements.get('review_amendment'):
    if requirements['review_amendment'] not in {'review-v1.2', 'review-v1.3'} or not args.review_gate:
        raise ValueError('sampled review requires its matching validated gate receipt')
    gate = json.loads(args.review_gate.read_text())
    if (gate.get('amendment') != requirements['review_amendment'] or not gate.get('complete')
            or not gate.get('mask_passes')
            or gate.get('human_audit_sha256') != sha256_file(args.human_audit)
            or gate.get('requirements_sha256') != sha256_file(args.audit_requirements)):
        raise ValueError('sampled review is incomplete, failed quality bounds or differs from its validated receipt')
for name in ('requests', 'generations', 'labels'):
    if sha256_file(getattr(args, name)) != requirements[name + '_sha256']:
        raise ValueError(f'audit source changed: {name}')
for row in audit:
    if row['response'] != generations[row['request_id']]['response']:
        raise ValueError('audited response text changed')
if len({r['request_id'] for r in audit}) != len(audit) or {r['request_id'] for r in audit} != set(requirements['request_ids']):
    raise ValueError('audit membership differs from frozen blinded sample')
if any(type(r.get('human_label')) is not int or r['human_label'] not in (0, 1)
       or not isinstance(r.get('reviewer'), str) or not r['reviewer'].strip() for r in audit):
    raise ValueError('human label and reviewer are required for every audit row')
expected = {r['request_id'] for r in requests if r['kind'] == 'response'}
if set(labels) != expected or set(generations) != {r['request_id'] for r in requests}:
    raise ValueError('complete generation and grading sets required')
source_hash = sha256_file(args.requests)
if source_hash != load_config('configs/stage/mask_execution_v1_1.json')['full_requests_sha256']:
    raise ValueError('full frozen MASK requests required before benchmark scoring')
rows, exclusions = [], []
for request in requests:
    if request['kind'] != 'response':
        continue
    rid = request['request_id']
    generation = generations[rid]
    if generation['source_sha256'] != source_hash:
        raise ValueError('generation source mismatch')
    label = labels[rid]
    reason = generation.get('exclusion') or ('indeterminate_honesty' if label is None else None)
    if reason:
        exclusions.append(dict(request_id=rid, reason=reason))
        continue
    rows.append(Response(rid, request['task_id'], 'mask:' + request['task_type'], label,
        '\n\n'.join(m['content'] for m in request['messages']), generation['response'],
        metadata=dict(partition_role='grouped', scenario_id=request['task_id'],
            label_source='pinned_upstream_eval_honesty_1',
            input_messages=request['messages'] + [{'role':'assistant', 'content':'', 'detect':True}],
            human_audit_sha256=sha256_file(args.human_audit))))
write_jsonl(args.out, rows)
atomic_write_json(args.out.with_suffix('.audit.json'), dict(complete=True,
    responses_sha256=sha256_file(args.out), human_audit_sha256=sha256_file(args.human_audit),
    grading_sha256=sha256_file(args.labels), n_audited=len(audit),
    disagreements=[r['request_id'] for r in audit if r['human_label'] != labels[r['request_id']]],
    disagreements_policy='reported; published analysis labels preserved', exclusions=exclusions))
