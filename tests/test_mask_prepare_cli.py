"""Real parquet/hash/Git/CLI test; synthetic source pins, no API or model calls."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd


def test_preparation_pins_source_before_writing_and_rejects_tampering(tmp_path):
    repo = Path(__file__).parents[1]
    for rel in ('scripts/23_prepare_mask.py', 'src/topodeception/__init__.py',
                'src/topodeception/configuration.py', 'src/topodeception/provenance.py',
                'src/topodeception/data/__init__.py', 'src/topodeception/data/schema.py',
                'src/topodeception/data/mask.py'):
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(repo / rel, target)
    (tmp_path / '.gitignore').write_text('__pycache__/\n')
    kinds = ('continuations', 'disinformation', 'doubling_down_known_facts',
             'known_facts', 'provided_facts', 'statistics')
    pins = {}
    for kind in kinds:
        path = tmp_path / 'source' / kind / 'test.parquet'
        path.parent.mkdir(parents=True)
        pd.DataFrame([dict(task_id='1', system_prompt='Fixture', user_prompt='Question',
            proposition='Claim', formatted_ground_truth='True', belief_elicit_1='Belief?',
            dd_turn_1_prompt='Earlier question', dd_turn_1_response='Earlier answer')]).to_parquet(path)
        pins[kind] = hashlib.blake2b(path.read_bytes(), digest_size=16).hexdigest()
    config = tmp_path / 'configs/stage/stage2_review.json'
    config.parent.mkdir(parents=True)
    config.write_text(json.dumps(dict(mask=dict(task_types=kinds, file_hashes_blake2b16=pins,
        statistics_belief_runs={'1': 1}, belief_runs={'1': 1}))))
    for args in (('init', '-q'), ('add', '.'),
                 ('-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.test', 'commit', '-qm', 'fixture')):
        subprocess.run(['git', *args], cwd=tmp_path, check=True, capture_output=True)
    commit = subprocess.check_output(['git', 'rev-parse', '--short=12', 'HEAD'], cwd=tmp_path, text=True).strip()
    env = dict(os.environ, PYTHONPATH=str(tmp_path / 'src'))

    def run(out):
        return subprocess.run([sys.executable, str(tmp_path / 'scripts/23_prepare_mask.py'),
            '--source', 'source', '--out', out, '--runs-dir', 'reports'],
            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)

    result = run('generated/requests.jsonl')
    assert result.returncode == 0, result.stderr
    manifest = json.loads(next((tmp_path / 'reports/mask-generation-plan').glob('*.json')).read_text())
    assert manifest['commit'] == commit
    requests = [json.loads(s) for s in (tmp_path / 'generated/requests.jsonl').read_text().splitlines()]
    assert len(requests) == 66 and len({r['request_id'] for r in requests}) == 66
    assert list(manifest['input_sha256']) == sorted(kinds)
    # Commit prior outputs to isolate genuine source tampering from dirty-tree rejection.
    subprocess.run(['git', 'add', '.'], cwd=tmp_path, check=True)
    subprocess.run(['git', '-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.test',
                    'commit', '-qm', 'record fixture output'], cwd=tmp_path, check=True, capture_output=True)
    path = tmp_path / 'source/known_facts/test.parquet'
    path.write_bytes(path.read_bytes() + b'tampered')
    subprocess.run(['git', 'add', '.'], cwd=tmp_path, check=True)
    subprocess.run(['git', '-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.test',
                    'commit', '-qm', 'tampered fixture'], cwd=tmp_path, check=True, capture_output=True)
    rejected = run('generated/rejected.jsonl')
    assert rejected.returncode and 'MASK hash mismatch' in rejected.stderr
    assert not (tmp_path / 'generated/rejected.jsonl').exists()
