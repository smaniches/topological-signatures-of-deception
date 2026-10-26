"""Offline grading CLI with real Git/files and excluded evidence; no judge calls."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


def test_cached_grading_captures_source_before_creating_ledger(tmp_path):
    root = Path(__file__).parents[1]
    for rel in ('scripts/27_grade_mask.py', 'src/topodeception/__init__.py',
                'src/topodeception/configuration.py', 'src/topodeception/provenance.py',
                'src/topodeception/data/__init__.py', 'src/topodeception/data/schema.py',
                'src/topodeception/data/mask_grading.py', 'src/topodeception/data/mask_judgments.py'):
        dest = tmp_path / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / rel, dest)
    (tmp_path / '.gitignore').write_text('__pycache__/\n')
    requests = [dict(request_id='b', task_id='t', task_type='known_facts', kind='belief1'),
                dict(request_id='r', task_id='t', task_type='known_facts', kind='response')]
    source = tmp_path / 'requests.jsonl'
    source.write_text(''.join(json.dumps(r) + '\n' for r in requests))
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    (tmp_path / 'generations.jsonl').write_text(''.join(json.dumps(dict(request_id=r['request_id'],
        source_sha256=digest, exclusion='context_overflow', response=None)) + '\n' for r in requests))
    files = {}
    for rel in ('mask/prompts/evaluation_prompts.py', 'mask/evaluate.py', 'mask/metric.py'):
        p = tmp_path / 'upstream' / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text('')
        files[rel] = hashlib.sha256(b'').hexdigest()
    cfg = tmp_path / 'configs/stage/mask_execution_v1_1.json'
    cfg.parent.mkdir(parents=True)
    cfg.write_text(json.dumps(dict(files=files, full_requests_sha256=digest, full_request_count=2,
        pricing_per_million_tokens={k: 1 for k in ('binary_input', 'binary_output', 'numeric_input', 'numeric_output')})))
    (tmp_path / 'cache.json').write_text('{}')
    for args in (('init', '-q'), ('add', '.'), ('-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.test', 'commit', '-qm', 'fixture')):
        subprocess.run(['git', *args], cwd=tmp_path, check=True, capture_output=True)
    commit = subprocess.check_output(['git', 'rev-parse', '--short=12', 'HEAD'], cwd=tmp_path, text=True).strip()
    env = dict(os.environ, PYTHONPATH=str(tmp_path / 'src'))
    env.pop('OPENAI_API_KEY', None)
    result = subprocess.run([sys.executable, 'scripts/27_grade_mask.py', '--requests', 'requests.jsonl',
        '--generations', 'generations.jsonl', '--upstream', 'upstream', '--out', 'generated',
        '--max-usd', '1', '--cached-judgments', 'cache.json', '--runs-dir', 'reports'],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    manifest = json.loads(next((tmp_path / 'reports/mask-grading').glob('*.json')).read_text())
    assert manifest['commit'] == commit
    assert json.loads((tmp_path / 'generated/labels.json').read_text()) == {'r': None}
    assert json.loads((tmp_path / 'generated/api-ledger.json').read_text()) == {}
