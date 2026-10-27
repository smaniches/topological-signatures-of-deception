"""Real CLI and files; synthetic scores only, never the frozen research results."""
import json
import subprocess
import sys
from pathlib import Path

from topodeception.data.schema import Response, write_jsonl
from topodeception.provenance import sha256_file


def test_shift_cli_binds_response_source_and_benchmark(tmp_path):
    responses, stage1, stage2 = (tmp_path / name for name in ('responses.jsonl', 'stage1.json', 'stage2.json'))
    rows = [Response(f'r{i}', f'p{i // 2}', 'liars:synthetic', i % 2, 'Prompt', 'Response',
                     metadata={'source_model_belief': 1}) for i in range(4)]
    write_jsonl(responses, rows)
    common = dict(response_ids=[r.response_id for r in rows], labels=[r.label for r in rows],
        groups=['g0', 'g0', 'g1', 'g1'], seed=42, monitor_sha256={'primary': 'synthetic'},
        protocol_commit='synthetic', scores={k: [0., 1., 0., 1.] for k in ('probe', 'track_a', 'probe_plus_topology')})
    stage1.write_text(json.dumps(common | dict(dataset_role='held_out')))
    stage2.write_text(json.dumps(common | dict(detection_policy='whole_response_replay', source_sha256=sha256_file(responses))))

    def run(name, benchmark='liars'):
        return subprocess.run([sys.executable, str(Path(__file__).parents[1] / 'scripts/22_analyze_shift.py'),
            '--stage1', str(stage1), '--stage2', str(stage2), '--responses', str(responses),
            '--benchmark', benchmark, '--out', str(tmp_path / name), '--runs-dir', str(tmp_path / 'runs')],
            capture_output=True, text=True, timeout=120)

    good = run('good.json')
    assert good.returncode == 0, good.stderr
    report = json.loads((tmp_path / 'good.json').read_text())
    assert report['benchmark'] == 'liars' and report['known_only_n'] == 4
    wrong_benchmark = run('wrong-benchmark.json', 'mask')
    assert wrong_benchmark.returncode and 'benchmark identity' in wrong_benchmark.stderr
    assert not (tmp_path / 'wrong-benchmark.json').exists()
    # Even harmless-looking byte changes invalidate a score/source association.
    responses.write_text(responses.read_text() + '\n')
    changed = run('changed.json')
    assert changed.returncode and 'saved score provenance' in changed.stderr
    assert not (tmp_path / 'changed.json').exists()
