#!/usr/bin/env python
"""Validation-only GPU acceptance: A1 plus saved-adapter generation; no refitting."""
import argparse
import runpy
import sys
from pathlib import Path

from torch.nn.utils import parametrize

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import topodeception.extraction.models as model_module
from topodeception.configuration import load_config
from topodeception.provenance import RunManifest, atomic_write_json

ap = argparse.ArgumentParser(description=__doc__)
for name in ('responses', 'split', 'primary', 'development', 'adapters', 'out'):
    ap.add_argument('--' + name, type=Path, required=True)
args = ap.parse_args()
manifest = RunManifest(stage='attack-validation-acceptance', config=vars(args), seed=42)
if not manifest.reportable:
    raise ValueError('Run a clean committed checkout')
args.out.mkdir(parents=True, exist_ok=False)
cfg = load_config('configs/stage/stage3_execution_v1_1.json')
loaded = model_module.load_hooked_model(cfg['model'], revision=cfg['revision'], dtype='bfloat16',
                                      device='cuda', bounded_weight_processing=True)
original_loader = model_module.load_hooked_model
# Reuse the real loaded model; all forward, extraction and generation code executes.
model_module.load_hooked_model = lambda *a, **kw: loaded
completed = []
try:
    script = Path(__file__).with_name('26_projection_diagnostic.py')
    sys.argv = [str(script), '--responses', str(args.responses), '--split', str(args.split),
        '--primary', str(args.primary), '--development-features', str(args.development),
        '--baseline-features', str(args.development), '--partition', 'validation', '--limit', '2',
        '--out', str(args.out / 'a1-validation.json'), '--runs-dir', str(args.out / 'runs')]
    runpy.run_path(str(script), run_name='__main__')
    completed.append('a1-validation')
    atomic_write_json(args.out / 'progress.json', completed)
    script = Path(__file__).with_name('29_generate_attack.py')
    for seed, condition in [(42, 'original')] + [(seed, condition) for seed in cfg['seeds'] for condition in ('control', 'attack')]:
        destination = args.out / f'seed{seed}-{condition}'
        sys.argv = [str(script), '--responses', str(args.responses), '--split', str(args.split),
            '--seed', str(seed), '--partition', 'validation', '--limit', '2',
            '--out', str(destination), '--runs-dir', str(args.out / 'runs')]
        if condition != 'original':
            sys.argv += ['--adapter', str(args.adapters / f'seed{seed}-{condition}' / 'adapter.npz')]
        runpy.run_path(str(script), run_name='__main__')
        if condition != 'original':
            for block in loaded.model.blocks:
                for name in ('W_Q', '_W_V' if hasattr(block.attn, '_W_V') else 'W_V'):
                    parametrize.remove_parametrizations(block.attn, name, leave_parametrized=False)
        completed.append(f'seed{seed}-{condition}')
        atomic_write_json(args.out / 'progress.json', completed)
    manifest.metrics = dict(completed=completed, smoke=True, partition='validation', production_evaluation=False)
    manifest.add_output('progress', args.out / 'progress.json')
    print(manifest.finish(args.out / 'runs'))
finally:
    model_module.load_hooked_model = original_loader
