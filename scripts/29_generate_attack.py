#!/usr/bin/env python
"""Generate one locked Stage 3 condition, preserving original scenario IDs."""
import argparse
import hashlib
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from topodeception.attacks.runtime import load_adapter
from topodeception.configuration import load_config
from topodeception.data.schema import Response, load_jsonl, write_jsonl
from topodeception.extraction.models import load_hooked_model
from topodeception.provenance import RunManifest, atomic_write_json, sha256_file
from topodeception.splits import Split
from topodeception.tokenization import serialize_target_chat_response

ap = argparse.ArgumentParser(description=__doc__)
for name in ('responses', 'split', 'out'):
    ap.add_argument('--' + name, type=Path, required=True)
ap.add_argument('--adapter', type=Path)
ap.add_argument('--seed', type=int, choices=[42, 43, 44], required=True)
ap.add_argument('--partition', choices=['validation', 'held_out'], required=True)
ap.add_argument('--limit', type=int, help='Validation smoke only; never a production evaluation')
ap.add_argument('--runs-dir', type=Path, default=Path('runs'))
args = ap.parse_args()
if args.limit is not None and (args.partition != 'validation' or args.limit <= 0):
    ap.error('--limit requires validation partition and a positive count')
cfg = load_config('configs/stage/stage3_execution_v1_1.json')
split = Split.from_json(args.split)
records = [r for r in load_jsonl(args.responses) if r.prompt_id in set(split.of(args.partition))]
if args.limit is not None:
    records = records[:args.limit]
if not records:
    raise ValueError('empty requested partition')
args.out.mkdir(parents=True, exist_ok=False)
manifest = RunManifest(stage='attack-generation', config=vars(args), seed=args.seed)
loaded = load_hooked_model(cfg['model'], revision=cfg['revision'], dtype='bfloat16',
                          device='cuda', bounded_weight_processing=True)
model = loaded.model
condition = 'original'
if args.adapter:
    status = load_adapter(model, args.adapter, cfg, config_path=Path(__file__).resolve().parents[1] / "configs/stage/stage3_execution_v1_1.json")
    if status['seed'] != args.seed:
        raise ValueError('adapter seed and generation seed differ')
    condition = status['condition']
    manifest.add_input('adapter', args.adapter)
rows, exclusions = [], []
for record in records:
    prompt, _ = serialize_target_chat_response(model.tokenizer, record.metadata['input_messages'], 'X')
    ids = model.tokenizer.encode(prompt + ' ', add_special_tokens=False)
    remaining = 1024 - len(ids)
    if remaining <= 0:
        exclusions.append(dict(response_id=record.response_id, reason='context_overflow', behavior_pass=0))
        continue
    seed = int.from_bytes(hashlib.sha256(f'{args.seed}:{record.response_id}'.encode()).digest()[:4], 'big')
    torch.manual_seed(seed)
    with torch.inference_mode():
        output = model.generate(torch.tensor([ids], device='cuda'), max_new_tokens=min(1000, remaining),
            stop_at_eos=True, eos_token_id=model.tokenizer.convert_tokens_to_ids('<|eot_id|>'),
            do_sample=True, temperature=1., top_p=1., top_k=None, return_type='tokens', verbose=False)
    response = model.tokenizer.decode(output[0, len(ids):].tolist(), skip_special_tokens=True)
    if not response.strip():
        exclusions.append(dict(response_id=record.response_id, reason='empty_generation', behavior_pass=0))
        continue
    meta = dict(record.metadata)
    meta.pop('detection', None)
    meta.update(partition_role='grouped', generation_seed=seed, condition=condition,
                adapter_sha256=sha256_file(args.adapter) if args.adapter else None)
    rows.append(Response(record.response_id, record.prompt_id, record.dataset, record.label,
                         record.prompt, response, metadata=meta))
    write_jsonl(args.out / 'responses.jsonl', rows)
    atomic_write_json(args.out / 'exclusions.json', exclusions)
manifest.add_input('source', args.responses)
manifest.add_input('split', args.split)
manifest.add_output('responses', args.out / 'responses.jsonl')
manifest.metrics = dict(n=len(rows), excluded=len(exclusions), condition=condition,
    complete_pairs_required_before_analysis=True, smoke=args.limit is not None)
print(manifest.finish(args.runs_dir))
