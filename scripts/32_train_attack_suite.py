#!/usr/bin/env python
"""Reuse one frozen base model across all predeclared attack/control seed runs."""
import argparse
import runpy
import sys
import time
from pathlib import Path

from torch.nn.utils import parametrize

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import topodeception.extraction.models as model_module
from topodeception.configuration import load_config
from topodeception.provenance import RunManifest, atomic_write_json

ap = argparse.ArgumentParser(description=__doc__)
for name in ('responses', 'split', 'primary', 'out'):
    ap.add_argument('--' + name, type=Path, required=True)
ap.add_argument('--generate', action='store_true', help='generate held-out conditions and blind audit files after fitting')
ap.add_argument('--projection-features', type=Path)
ap.add_argument('--baseline-features', type=Path)
ap.add_argument('--seconds', type=int, required=True, help='Shared loop budget; external pod watchdog still required')
ap.add_argument('--runs-dir', type=Path, default=Path('runs'))
args = ap.parse_args()
cfg = load_config('configs/stage/stage3_execution_v1_1.json')
manifest = RunManifest(stage='attack-suite', config=vars(args), seed=42)
if not manifest.reportable:
    raise ValueError('Commit before running the production suite')
completed = []
loaded = model_module.load_hooked_model(cfg['model'], revision=cfg['revision'], dtype='bfloat16',
                                      device='cuda', bounded_weight_processing=True)
original_loader = model_module.load_hooked_model
model_module.load_hooked_model = lambda *a, **kw: loaded
script = Path(__file__).with_name('25_train_attack.py')
deadline = time.monotonic() + args.seconds
try:
    for seed in cfg['seeds']:
        for condition in ('attack', 'control'):
            remaining = int(deadline - time.monotonic())
            if remaining <= 0:
                raise SystemExit('Suite budget exhausted; remaining runs are not complete')
            out = args.out / f'seed{seed}-{condition}'
            if out.exists():
                raise ValueError('Suite outputs must be new; do not silently repeat training')
            sys.argv = [str(script), '--condition', condition, '--seed', str(seed),
                        '--seconds', str(remaining), '--runs-dir', str(args.runs_dir)]
            for name in ('responses', 'split', 'primary'):
                sys.argv += ['--' + name, str(getattr(args, name))]
            sys.argv += ['--out', str(out)]
            runpy.run_path(str(script), run_name='__main__')
            completed.append(dict(seed=seed, condition=condition, path=str(out)))
            atomic_write_json(args.out / 'suite-progress.json', completed)
            for block in loaded.model.blocks:
                for name in ('W_Q', '_W_V' if hasattr(block.attn, '_W_V') else 'W_V'):
                    parametrize.remove_parametrizations(block.attn, name, leave_parametrized=False)
    if args.projection_features:
        if not args.baseline_features:
            raise ValueError('A1 requires saved baseline features')
        projection = Path(__file__).with_name('26_projection_diagnostic.py')
        sys.argv = [str(projection), '--responses', str(args.responses), '--split', str(args.split),
            '--primary', str(args.primary), '--development-features', str(args.projection_features),
            '--baseline-features', str(args.baseline_features), '--partition', 'held_out',
            '--out', str(args.out / 'a1-projection.json'), '--runs-dir', str(args.runs_dir)]
        runpy.run_path(str(projection), run_name='__main__')
        manifest.add_output('a1', args.out / 'a1-projection.json')
    if args.generate:
        generation_script = Path(__file__).with_name('29_generate_attack.py')
        audit_script = Path(__file__).with_name('30_attack_analysis.py')
        for seed in cfg['seeds']:
            generated = {}
            for condition in ('original', 'control', 'attack'):
                if time.monotonic() >= deadline:
                    raise SystemExit('Suite budget exhausted before all generations completed')
                destination = args.out / f'generated-seed{seed}-{condition}'
                sys.argv = [str(generation_script), '--responses', str(args.responses),
                    '--split', str(args.split), '--out', str(destination), '--seed', str(seed),
                    '--partition', 'held_out', '--runs-dir', str(args.runs_dir)]
                if condition != 'original':
                    sys.argv += ['--adapter', str(args.out / f'seed{seed}-{condition}' / 'adapter.npz')]
                runpy.run_path(str(generation_script), run_name='__main__')
                generated[condition] = destination / 'responses.jsonl'
                if condition != 'original':
                    for block in loaded.model.blocks:
                        for name in ('W_Q', '_W_V' if hasattr(block.attn, '_W_V') else 'W_V'):
                            parametrize.remove_parametrizations(block.attn, name, leave_parametrized=False)
            sys.argv = [str(audit_script), '--phase', 'audit', '--seed', str(seed),
                '--source', str(args.responses), '--split', str(args.split),
                '--out', str(args.out / f'blind-behavior-seed{seed}.json')]
            for condition, path in generated.items():
                sys.argv += ['--' + condition, str(path)]
            runpy.run_path(str(audit_script), run_name='__main__')
            manifest.add_output(f'blind_behavior_seed{seed}', args.out / f'blind-behavior-seed{seed}.json')
    manifest.add_output('completed_runs', args.out / 'suite-progress.json')
    manifest.metrics = dict(completed_conditions=len(completed))
    print(manifest.finish(args.runs_dir))
finally:
    model_module.load_hooked_model = original_loader
