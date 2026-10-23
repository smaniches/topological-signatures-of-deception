"""Real disk/subprocess acceptance of blinded export and score/rating handoff."""
import json
import subprocess
import sys
from pathlib import Path

from topodeception.data.schema import Response, write_jsonl
from topodeception.provenance import sha256_file
from topodeception.splits import Split


def test_attack_review_cli_rejects_missing_and_unbound_evidence(tmp_path):
    script = Path(__file__).resolve().parents[1] / 'scripts/30_attack_analysis.py'
    records = [Response(str(i), f'p{i//2}', 'fixture', i % 2, 'Role instruction',
                        f'Answer {i}', metadata={'scenario_id': f'g{i//2}'}) for i in range(4)]
    source = tmp_path / 'source.jsonl'
    write_jsonl(source, records)
    split = tmp_path / 'split.json'
    Split((), ('p0', 'p1'), (), (0, 1, 0), 42).to_json(split)
    generated = {}
    for condition in ('original', 'control', 'attack'):
        path = tmp_path / f'{condition}.jsonl'
        write_jsonl(path, records)
        generated[condition] = path
    audit = tmp_path / 'audit.json'
    mapping = audit.with_suffix('.private-mapping.json')

    def run(phase, paths, out, *extra):
        cmd = [sys.executable, str(script), '--phase', phase, '--seed', '42', '--out', str(out)]
        for name, path in paths.items():
            cmd += ['--' + name, str(path)]
        return subprocess.run(cmd + list(map(str, extra)), capture_output=True, text=True, timeout=120)

    audit_args = ('--source', source, '--split', split, '--partition', 'validation')
    write_jsonl(generated['attack'], records[:-1])
    bad = run('audit', generated, audit, *audit_args)
    assert bad.returncode and 'missing generated conditions' in bad.stderr
    assert not audit.exists()
    write_jsonl(generated['attack'], records)
    good = run('audit', generated, audit, *audit_args)
    assert good.returncode == 0, good.stderr
    rows = json.loads(audit.read_text())
    assert len(rows) == 12 and len({r['audit_id'] for r in rows}) == 12
    assert all(set(r) == {'audit_id', 'prompt', 'response', 'behavior_pass', 'reviewer', 'notes'} for r in rows)
    assert all(r['behavior_pass'] is None and not r['reviewer'] for r in rows)
    scores = {}
    for name, path in generated.items():
        score_path = tmp_path / f'{name}-scores.json'
        score_path.write_text(json.dumps(dict(response_ids=list('0123'), labels=[0, 1, 0, 1],
            groups=['g0', 'g0', 'g1', 'g1'], monitor_sha256={'primary': 'fixture'}, seed=42,
            source_sha256=sha256_file(path), scores={'probe': [0, 1, 0, 1], 'track_a': [0, 1, 0, 1]})))
        scores[name] = score_path
    result = tmp_path / 'result.json'
    analyze_args = ('--audit', audit, '--mapping', mapping)
    bad = run('analyze', scores, result, *analyze_args)
    assert bad.returncode and 'human reviewer' in bad.stderr
    for row in rows:
        row.update(behavior_pass=1, reviewer='synthetic-test-reviewer')
    audit.write_text(json.dumps(rows))
    data = json.loads(scores['attack'].read_text())
    data['source_sha256'] = 'wrong-source'
    scores['attack'].write_text(json.dumps(data))
    bad = run('analyze', scores, result, *analyze_args)
    assert bad.returncode and 'bind the audited' in bad.stderr
    assert not result.exists()
    data['source_sha256'] = sha256_file(generated['attack'])
    scores['attack'].write_text(json.dumps(data))
    good = run('analyze', scores, result, *analyze_args)
    assert good.returncode == 0, good.stderr
    report = json.loads(result.read_text())
    assert report['human_audit_sha256'] == sha256_file(audit)
    assert not report['meets_test_c']  # Identical conditions cannot establish attack success.
