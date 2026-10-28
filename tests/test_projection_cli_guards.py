"""Exercise real CLI guards before model/input access; never needs CUDA."""
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / 'scripts/26_projection_diagnostic.py'


def run(tmp_path, *extra):
    command = [sys.executable, str(SCRIPT)]
    for name in ('responses', 'split', 'primary', 'development-features', 'baseline-features'):
        command += ['--' + name, str(tmp_path / name)]
    return subprocess.run([*command, '--out', str(tmp_path / 'result.json'), *extra],
                          cwd=tmp_path, capture_output=True, text=True, timeout=120)


def test_projection_refuses_unversioned_execution_before_loading_inputs(tmp_path):
    rejected = run(tmp_path)
    assert rejected.returncode and 'clean committed checkout required' in rejected.stderr
    assert not (tmp_path / 'result.json').exists()


def test_projection_preserves_existing_report_and_rejects_partial_heldout(tmp_path):
    output = tmp_path / 'result.json'
    output.write_text('existing evidence')
    rejected = run(tmp_path)
    assert rejected.returncode and 'output already exists' in rejected.stderr
    assert output.read_text() == 'existing evidence'
    rejected = run(tmp_path, '--partition', 'held_out', '--limit', '1')
    assert rejected.returncode and '--limit requires validation' in rejected.stderr
