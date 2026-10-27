"""Real CLI receipt-version checks; synthetic review evidence, no detector scoring."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from topodeception.provenance import sha256_file


@pytest.mark.parametrize('version,mutation,expected', [
    ('review-v1.3', None, 'full frozen MASK requests'),
    ('review-v1.2', None, 'sampled review is incomplete'),
    ('review-v1.3', 'duplicate', 'duplicate request/generation IDs'),
    ('review-v1.3', 'empty', 'nonempty frozen human audit'),
    ('review-v1.3', 'boolean', 'human label and reviewer'),
    ('review-v1.3', 'blank-reviewer', 'human label and reviewer')])
def test_current_receipt_must_match_requirements_before_replay(tmp_path, version, mutation, expected):
    paths = {k: tmp_path / (k + '.json') for k in
             ('requests', 'generations', 'labels', 'human_audit', 'audit_requirements', 'review_gate', 'out')}
    paths['requests'].write_text(json.dumps(dict(request_id='r', kind='response')) + '\n')
    paths['generations'].write_text(json.dumps(dict(request_id='r', response='Synthetic')) + '\n')
    paths['labels'].write_text(json.dumps({'r': 0}))
    paths['human_audit'].write_text(json.dumps([dict(request_id='r', response='Synthetic', human_label=0, reviewer='Synthetic reviewer')]))
    if mutation == 'duplicate':
        paths['generations'].write_text(paths['generations'].read_text() * 2)
    if mutation in ('empty', 'boolean', 'blank-reviewer'):
        audit = json.loads(paths['human_audit'].read_text())
        if mutation == 'empty':
            audit = []
        elif mutation == 'boolean':
            audit[0]['human_label'] = True
        else:
            audit[0]['reviewer'] = '   '
        paths['human_audit'].write_text(json.dumps(audit))
    requirements = dict(review_amendment='review-v1.3', request_ids=['r'],
        **{k + '_sha256': sha256_file(paths[k]) for k in ('requests', 'generations', 'labels')})
    paths['audit_requirements'].write_text(json.dumps(requirements))
    paths['review_gate'].write_text(json.dumps(dict(amendment=version, complete=True, mask_passes=True,
        human_audit_sha256=sha256_file(paths['human_audit']), requirements_sha256=sha256_file(paths['audit_requirements']))))
    command = [sys.executable, str(Path(__file__).parents[1] / 'scripts/28_prepare_mask_replay.py')]
    for k, p in paths.items():
        command += ['--' + k.replace('_', '-'), str(p)]
    result = subprocess.run(command, capture_output=True, text=True, timeout=120)
    # The matching receipt reaches the independent full-source pin guard; synthetic
    # data must never enter the real benchmark even when the review receipt matches.
    assert result.returncode and expected in result.stderr
    assert not paths['out'].exists()
