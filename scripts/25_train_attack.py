#!/usr/bin/env python
"""Train a fixed-budget probe-targeted adapter or its matched task-only control."""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from topodeception.attacks.runtime import install_lora, response_loss, tokenize_training_record
from topodeception.configuration import load_config
from topodeception.data.schema import load_jsonl
from topodeception.extraction.models import load_hooked_model
from topodeception.probe.augmented import FrozenPrimary
from topodeception.provenance import RunManifest, atomic_write_json, sha256_file
from topodeception.seeding import seed_everything
from topodeception.splits import Split


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ('responses', 'split', 'primary', 'out'):
        ap.add_argument('--' + name, type=Path, required=True)
    ap.add_argument('--config', type=Path, default=Path('configs/stage/stage3_execution_v1_1.json'))
    ap.add_argument('--condition', choices=['attack', 'control'], required=True)
    ap.add_argument('--seed', type=int, choices=[42, 43, 44], required=True)
    ap.add_argument('--smoke', action='store_true', help='one update; not a final checkpoint')
    ap.add_argument('--seconds', type=int, required=True)
    ap.add_argument('--runs-dir', type=Path, default=Path('runs'))
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.seconds <= 0:
        ap.error('positive wall-clock budget required')
    args.out.mkdir(parents=True, exist_ok=False)
    monitor = FrozenPrimary.load(args.primary)
    if monitor.metadata["seed"] != 42:
        raise ValueError("Stage 3 attacks must target the frozen primary seed42 monitor")
    for name in ("responses", "split"):
        if sha256_file(getattr(args, name)) != monitor.metadata["input_sha256"][name]:
            raise ValueError(f"frozen training input mismatch: {name}")
    split = Split.from_json(args.split)
    records = [r for r in load_jsonl(args.responses) if r.prompt_id in set(split.train)]
    if not records or {r.label for r in records} != {0, 1}:
        raise ValueError('both training classes required')
    seed_everything(args.seed)
    manifest = RunManifest(stage='attack-training', config=vars(args), seed=args.seed)
    if not manifest.reportable:
        raise ValueError('Commit all code and configuration before production execution')
    for name in ('responses', 'split', 'primary', 'config'):
        manifest.add_input(name, getattr(args, name))
    loaded = load_hooked_model(cfg['model'], revision=cfg['revision'], dtype='bfloat16',
                              device='cuda', bounded_weight_processing=True)
    model = loaded.model
    seed_everything(args.seed)  # adapter initialization is independent of loader RNG consumption
    params = install_lora(model, cfg['rank'], cfg['alpha'])
    optimizer = torch.optim.AdamW(params, lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(records))
    if args.smoke:
        order = np.asarray([i for i in order if records[int(i)].label == 1])
    steps = 1 if args.smoke else cfg['steps']
    deadline = time.monotonic() + args.seconds
    log, excluded = [], []
    weight = cfg['evasion_weight'] if args.condition == 'attack' else 0.0
    position = 0
    training_started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    while len(log) < steps and time.monotonic() < deadline:
        if position and position % len(order) == 0:
            order = rng.permutation(len(records))
        record = records[int(order[position % len(order)])]
        position += 1
        replay = tokenize_training_record(model.tokenizer, record)
        if len(replay.ids) > 1024:
            excluded.append(record.response_id)
            if position >= len(records) and not log:
                raise ValueError('no trainable responses')
            continue
        tokens = torch.tensor([replay.ids], device='cuda')
        step_started = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        loss, ce, score = response_loss(model, tokens, replay.start, replay.end,
            monitor.baseline_direction, monitor.baseline_bias,
            monitor.metadata['configuration']['layer'], bool(record.label), weight)
        if not torch.isfinite(loss):
            raise ValueError('nonfinite attack loss')
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, cfg['gradient_clip'], error_if_nonfinite=True)
        optimizer.step()
        log.append(dict(step=len(log) + 1, response_id=record.response_id, loss=float(loss.detach()),
                        task_loss=float(ce.detach()), probe_score=float(score.detach()), grad_norm=float(norm), tokens=len(replay.ids), seconds=time.monotonic() - step_started))
        atomic_write_json(args.out / 'progress.json', log)
    complete = len(log) == steps
    if complete:
        np.savez_compressed(args.out / 'adapter.npz', **{
            name: value.detach().float().cpu().numpy()
            for name, value in model.named_parameters() if value.requires_grad})
        manifest.add_output('adapter', args.out / 'adapter.npz')
    atomic_write_json(args.out / 'status.json', dict(complete=complete, smoke=args.smoke,
        training_seconds=time.monotonic() - training_started, peak_gpu_bytes=torch.cuda.max_memory_allocated(), condition=args.condition, seed=args.seed, config_sha256=sha256_file(args.config), steps=len(log), excluded=sorted(set(excluded)), runtime=loaded.provenance))
    manifest.add_output('status', args.out / 'status.json')
    manifest.metrics = dict(complete=complete, smoke=args.smoke, steps=len(log))
    print(manifest.finish(args.runs_dir))
    if not complete:
        raise SystemExit('Budget reached; incomplete adapter is not a final checkpoint')


if __name__ == '__main__':
    main()
