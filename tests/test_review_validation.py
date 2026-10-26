import json
import runpy
from pathlib import Path

import pytest

load_review = runpy.run_path(str(Path(__file__).parents[1] / "scripts/49_validate_sampled_review.py"))["load_review"]


def test_blank_reviews_and_changed_material_fail_closed(tmp_path):
    template, rated = tmp_path / "template.json", tmp_path / "rated.json"
    row = dict(audit_id="synthetic-only", response="synthetic response", human_label=None,
               reviewer="", uncertain=False, notes="")
    template.write_text(json.dumps([row]))
    rated.write_text(json.dumps([row]))
    with pytest.raises(ValueError, match="human reviewer"):
        load_review(template, rated)
    rated.write_text(json.dumps([dict(row, reviewer="synthetic-test", response="changed")]))
    with pytest.raises(ValueError, match="text changed"):
        load_review(template, rated)
    rated.write_text(json.dumps([dict(row, reviewer="synthetic-test"), dict(row, reviewer="synthetic-test")]))
    with pytest.raises(ValueError, match="membership"):
        load_review(template, rated)


def test_full_census_receipt_contains_complete_behavior_and_keeps_scoring_pending(tmp_path):
    import subprocess
    import sys

    from topodeception.provenance import atomic_write_json, sha256_file

    packet, ratings, out = (tmp_path / name for name in ('packet', 'ratings', 'out'))
    packet.mkdir()
    ratings.mkdir()
    quality, behavior, mapping = [], [], {}
    for i in range(240):
        aid, label = f'q{i}', i // 120
        quality.append(dict(audit_id=aid, response='Synthetic', human_label=None,
                            reviewer='', uncertain=False, notes=''))
        mapping[aid] = dict(predicted_label=label, request_id=f'request{i}')
    for c in ('original', 'control', 'attack'):
        for i in range(148):
            aid = f'{c}{i}'
            behavior.append(dict(audit_id=aid, response='Synthetic', behavior_pass=None,
                                 reviewer='', uncertain=False, notes=''))
            mapping[aid] = dict(condition=c, response_id=f'r{i}', scenario_id=f'g{i // 2}')
    rows = {'mask-quality': quality, 'behavior-primary': behavior,
            'mask-unresolved': [dict(audit_id='diagnostic', response='Synthetic', human_label=None,
                                    reviewer='', uncertain=False, notes='')],
            'second-reader': quality[:15] + behavior[:15]}
    for name, values in rows.items():
        atomic_write_json(packet / f'{name}.json', values)
        rated = []
        for row in values:
            r = dict(row, reviewer='second' if name == 'second-reader' else 'first', notes='Synthetic diagnostic')
            if 'behavior_pass' in r:
                r['behavior_pass'] = 0  # All conditions fail: absolute performance must remain visible.
            elif r['audit_id'] in mapping:
                r['human_label'] = mapping[r['audit_id']]['predicted_label']
            rated.append(r)
        atomic_write_json(ratings / f'{name}-rated.json', rated)
    atomic_write_json(packet / 'private-mapping.json', mapping)
    atomic_write_json(packet / 'manifest.json', dict(amendment='review-v1.3', behavior_seed=42,
        selected_scenarios=[f'g{i}' for i in range(74)],
        packet_sha256={p.name: sha256_file(p) for p in packet.glob('*.json')},
        inputs_sha256={k: 'synthetic' for k in ('requests', 'generations', 'labels')},
        condition_sha256={k: k for k in ('original', 'control', 'attack')}))
    result = subprocess.run([sys.executable, str(Path(__file__).parents[1] / 'scripts/49_validate_sampled_review.py'),
        '--packet', str(packet), '--ratings', str(ratings), '--out', str(out)],
        capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    receipt = json.loads((out / 'review-gate.json').read_text())
    assert receipt['mask_passes'] and receipt['complete']
    assert receipt['passes'] is None and receipt['behavior_passes'] is None
    assert all(len(r) == 148 and set(r.values()) == {0} for r in receipt['behavior_ratings'].values())
