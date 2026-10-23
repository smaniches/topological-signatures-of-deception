#!/usr/bin/env python
"""A1: derive the honest projection from training, intervene, measure downstream heads."""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from topodeception.attacks.runtime import extract_projected_attention, tokenize_training_record
from topodeception.data.schema import load_jsonl
from topodeception.extraction.models import load_hooked_model
from topodeception.extraction.store import read_shard
from topodeception.probe.augmented import FrozenPrimary
from topodeception.provenance import RunManifest, atomic_write_json, sha256_file
from topodeception.splits import Split


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ('responses', 'split', 'primary', 'development_features', 'baseline_features', 'out'):
        ap.add_argument('--' + name.replace('_', '-'), type=Path, required=True)
    ap.add_argument('--partition', choices=['validation', 'held_out'], default='validation')
    ap.add_argument('--limit', type=int)
    ap.add_argument('--runs-dir', type=Path, default=Path('runs'))
    args = ap.parse_args()
    if args.limit is not None and (args.partition != 'validation' or args.limit < 1):
        ap.error('--limit requires validation partition and a positive count')
    if args.out.exists():
        raise ValueError('diagnostic output already exists; preserve prior evidence')
    manifest = RunManifest(stage='a1-projection', config=vars(args), seed=42)
    if not manifest.reportable:
        raise ValueError('clean committed checkout required')
    monitor = FrozenPrimary.load(args.primary)
    cfg = monitor.metadata['configuration']
    for name in ("responses", "split"):
        if sha256_file(getattr(args, name)) != monitor.metadata["input_sha256"][name]:
            raise ValueError(f"frozen projection input mismatch: {name}")
    if sha256_file(args.development_features / "activations/manifest.json") != monitor.metadata["input_sha256"]["development_activations"]:
        raise ValueError("projection target must use the frozen training extraction")
    split = Split.from_json(args.split)
    records = list(load_jsonl(args.responses))
    honest = {r.response_id for r in records if r.prompt_id in set(split.train) and r.label == 0}
    unit = monitor.baseline_direction / np.linalg.norm(monitor.baseline_direction)
    total, count, seen = 0., 0, set()
    for row in read_shard(args.development_features, 'activations'):
        if row['record_id'] in honest:
            if row['record_id'] in seen:
                raise ValueError('duplicate honest training response')
            seen.add(row['record_id'])
            values = row[f"layer_{cfg['layer']}"] @ unit
            total += values.sum()
            count += len(values)
    if seen != honest or not count:
        raise ValueError('complete honest training activations required')
    target = float(total / count)
    selected = [r for r in records if r.prompt_id in set(split.of(args.partition))]
    if args.limit:
        selected = selected[:args.limit]
    loaded = load_hooked_model(cfg['model'], revision=cfg['revision'], dtype=cfg['dtype'],
                              device='cuda', bounded_weight_processing=True)
    model = loaded.model
    baseline = {r["record_id"]: r for r in read_shard(args.baseline_features, "trackA")}
    rows = []
    for record in selected:
        replay = tokenize_training_record(model.tokenizer, record)
        if len(replay.ids) > cfg['max_tokens']:
            rows.append(dict(response_id=record.response_id, exclusion='context_overflow'))
            continue
        saved = baseline[record.response_id]
        if list(map(int, saved['meta'])) != [replay.end, replay.start, record.label]:
            raise ValueError('saved baseline mask or label mismatch')
        outcomes = {'original': saved['divergences'] / (replay.end - replay.start)}
        projected = extract_projected_attention(model, torch.tensor([replay.ids], device='cuda'),
            replay.start, replay.end, unit, target, cfg['layer'])
        outcomes['projection'] = projected.divergences / (replay.end - replay.start)
        unchanged = (cfg['layer'] + 1) * model.cfg.n_heads
        if not np.array_equal(outcomes['original'][:unchanged], outcomes['projection'][:unchanged]):
            raise ValueError('attention at/below resid_post intervention changed unexpectedly')
        rows.append(dict(response_id=record.response_id, group=record.metadata['scenario_id'],
                         label=record.label, **outcomes))
        atomic_write_json(args.out, dict(target_projection=target, training_tokens=count,
            intervention_layer=cfg['layer'], unaffected_heads=list(range(unchanged)), rows=rows,
            limitation='Heads at/below intervention cannot change; probe suppression is by construction, not evidence for test c.'))
    for name in ('responses', 'split', 'primary'):
        manifest.add_input(name, getattr(args, name))
    manifest.add_input('baseline_features', args.baseline_features / 'trackA/manifest.json')
    manifest.add_input('training_features', args.development_features / 'activations/manifest.json')
    manifest.add_output('diagnostic', args.out)
    print(manifest.finish(args.runs_dir))


if __name__ == '__main__':
    main()
