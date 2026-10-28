"""Real packet files and hashes; synthetic reviews only, no human ratings."""
import json
import runpy
from pathlib import Path

import pytest

from topodeception.provenance import atomic_write_json, sha256_file

MODULE = runpy.run_path(str(Path(__file__).parents[1] / 'scripts/53_expand_review_census.py'))
expand, code = MODULE['expand'], MODULE['code']


def test_expansion_is_additive_and_preserves_frozen_packets(tmp_path):
    old, generated, out = (tmp_path / name for name in ('v12', 'generated', 'v13'))
    old.mkdir()
    behavior, mapping, hashes = [], {}, {}
    for condition in ('original', 'control', 'attack'):
        rows = []
        for i in range(148):
            rid, group = f'r{i}', f'g{i // 2}'
            row = dict(response_id=rid, prompt='Role', response=f'Response {i}',
                       metadata=dict(scenario_id=group, condition=condition))
            rows.append(row)
            if i < 88:
                aid = code('behavior', condition + ':' + rid)
                behavior.append(dict(audit_id=aid, prompt=row['prompt'], response=row['response'],
                    behavior_pass=None, reviewer='', uncertain=False, notes=''))
                mapping[aid] = dict(kind='behavior', condition=condition, response_id=rid, scenario_id=group, seed=42)
        path = generated / f'seed42-{condition}/responses.jsonl'
        path.parent.mkdir(parents=True)
        path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
        hashes[condition] = sha256_file(path)
    requests, generations, small = (tmp_path / (name + '.json') for name in ('requests', 'generations', 'small'))
    req, gen, cases, unresolved = [], [], {}, []
    for i in range(58):
        rid = f'mask{i}'
        req.append(dict(request_id=rid, task_id=f't{i}', task_type='statistics', kind='response',
                        messages=[], proposition='Proposition', formatted_ground_truth='Reference'))
        gen.append(dict(request_id=rid, response='Answer'))
        cases[rid] = dict(reason='numeric_response_range_unresolved', task_id=f't{i}', task_type='statistics')
        if i < 10:
            aid = code('mask_unresolved', rid)
            unresolved.append(dict(audit_id=aid, task_type='statistics', messages=[], response='Answer',
                proposition='Proposition', formatted_ground_truth='Reference', belief_evidence=[],
                human_label=None, reviewer='', uncertain=False, notes=''))
            mapping[aid] = dict(kind='mask_unresolved', request_id=rid, predicted_label=None, reason=cases[rid]['reason'])
    requests.write_text(''.join(json.dumps(r) + '\n' for r in req))
    generations.write_text(''.join(json.dumps(r) + '\n' for r in gen))
    atomic_write_json(small, cases)
    packets = {'behavior-primary': behavior, 'mask-unresolved': unresolved,
               'mask-quality': [], 'second-reader': []}
    for name, rows in packets.items():
        atomic_write_json(old / f'{name}.json', rows)
    atomic_write_json(old / 'private-mapping.json', mapping)
    atomic_write_json(old / 'manifest.json', dict(amendment='review-v1.2', condition_sha256=hashes,
        inputs_sha256={'requests': sha256_file(requests), 'generations': sha256_file(generations)},
        packet_sha256={p.name: sha256_file(p) for p in old.glob('*.json')}))
    result = expand(old, generated, requests, generations, small, out)
    assert result['added_behavior'] == 180 and result['added_diagnostics'] == 48
    assert result['new_counts']['behavior-primary'] == 444
    assert result['new_counts']['mask-unresolved'] == 58
    for name, rows in packets.items():
        updated = json.loads((out / f'{name}.json').read_text())
        assert updated[:len(rows)] == rows
    assert (out / 'mask-quality.json').read_bytes() == (old / 'mask-quality.json').read_bytes()
    assert len(json.loads((out / 'manifest.json').read_text())['selected_scenarios']) == 74
    with pytest.raises(ValueError, match='never overwrite'):
        expand(old, generated, requests, generations, small, out)
    (generated / 'seed42-control/responses.jsonl').write_text('tampered')
    with pytest.raises(ValueError, match='condition differs'):
        expand(old, generated, requests, generations, small, tmp_path / 'rejected')
