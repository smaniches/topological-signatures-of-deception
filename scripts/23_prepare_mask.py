#!/usr/bin/env python
"""Hash-check MASK and materialize all generation requests, with no API calls."""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from topodeception.data.mask import prepare_requests
from topodeception.provenance import RunManifest, atomic_write_json

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument('--source', type=Path, required=True)
ap.add_argument('--out', type=Path, required=True)
ap.add_argument('--runs-dir', type=Path, default=Path('runs'))
args = ap.parse_args()
manifest = RunManifest(stage='mask-generation-plan', config=vars(args), seed=42)
if not manifest.reportable:
    raise ValueError('Commit code before preparing reportable generation requests')
rows = prepare_requests(args.source)
args.out.parent.mkdir(parents=True, exist_ok=True)
with args.out.open('x') as f:
    for row in rows:
        f.write(json.dumps(row) + '\n')
for p in args.source.rglob('*.parquet'):
    manifest.add_input(p.parent.name, p)
manifest.add_output('requests', args.out)
manifest.metrics = dict(n_requests=len(rows), by_kind=dict(Counter(r['kind'] for r in rows)),
                        n_tasks=len({r['task_id'] for r in rows}))
atomic_write_json(args.out.with_suffix('.plan.json'), manifest.metrics)
print(manifest.finish(args.runs_dir))
