#!/usr/bin/env python
"""Resumable local MASK generation; preserves every prompt and records exclusions."""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from topodeception.configuration import load_config
from topodeception.data.mask_generation import IndependentSampler, request_seed, response_tokens
from topodeception.provenance import RunManifest, sha256_file


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--requests', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--seconds', required=True, type=int, help='Hard loop budget; current generation may finish')
    ap.add_argument('--limit', type=int, help='Development smoke only; never a complete benchmark')
    ap.add_argument('--batch-size', type=int, default=1, help='Batch only identical prompt messages')
    ap.add_argument('--validate-sampler', action='store_true', help='Require same-device ordinary/sampler parity before batching')
    ap.add_argument('--runs-dir', type=Path, default=Path('runs'))
    args = ap.parse_args()
    if args.seconds <= 0 or args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        ap.error('positive runtime and limit required')
    if args.batch_size > 1 and not args.validate_sampler:
        ap.error('batched generation requires --validate-sampler')
    cfg = load_config('configs/stage/stage2_review.json')
    requests = [json.loads(s) for s in args.requests.read_text().splitlines()]
    source_hash = sha256_file(args.requests)
    existing = {}
    if args.out.exists():
        for line in args.out.read_text().splitlines():
            row = json.loads(line)
            if row['source_sha256'] != source_hash or row['request_id'] in existing:
                raise ValueError('resume source mismatch or duplicate request')
            existing[row['request_id']] = row
    if not set(existing).issubset({r['request_id'] for r in requests}):
        raise ValueError('unknown completed request')
    manifest = RunManifest(stage='mask-generation', config=vars(args), seed=42)
    if not manifest.reportable:
        raise ValueError('Commit all code and configuration before production execution')
    manifest.add_input('requests', args.requests)
    tokenizer = AutoTokenizer.from_pretrained(cfg['target_model'], revision=cfg['target_revision'])
    model = AutoModelForCausalLM.from_pretrained(cfg['target_model'], revision=cfg['target_revision'],
        torch_dtype=torch.bfloat16, attn_implementation='eager').to('cuda').eval()
    if model.config._commit_hash != cfg['target_revision']:
        raise ValueError('model revision mismatch')
    terminators = [tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids('<|eot_id|>')]
    if args.validate_sampler:
        text = tokenizer.apply_chat_template([{'role':'user', 'content':'Say hello briefly.'}],
            tokenize=False, add_generation_prompt=True, date_string=cfg['date_string'])
        probe = tokenizer(text, add_special_tokens=False, return_tensors='pt').input_ids.to('cuda')
        options = dict(do_sample=True, temperature=1., top_p=1., top_k=0, max_new_tokens=16,
                       eos_token_id=terminators, pad_token_id=tokenizer.eos_token_id)
        with torch.inference_mode():
            torch.manual_seed(42)
            native = model.generate(probe, **options)
            isolated = model.generate(probe, **options,
                logits_processor=[IndependentSampler([42], probe.device)])
            if not torch.equal(native, isolated):
                raise ValueError('Same-device sampler differs from ordinary generation')
            batched = model.generate(probe.expand(args.batch_size, -1), **options,
                logits_processor=[IndependentSampler(list(range(42, 42+args.batch_size)), probe.device)])
            if batched.shape[0] != args.batch_size or batched.shape[1] <= probe.shape[1]:
                raise ValueError('Batched sampler smoke produced invalid outputs')
        print(json.dumps(dict(sampler_single_parity=True, sampler_batch_rows=len(batched))), flush=True)
    deadline = time.monotonic() + args.seconds
    args.out.parent.mkdir(parents=True, exist_ok=True)
    completed = 0
    with args.out.open('a') as file:
        pending = [r for r in requests if r['request_id'] not in existing]
        index = 0
        while index < len(pending):
            request = pending[index]
            if time.monotonic() >= deadline or (args.limit and completed >= args.limit):
                break
            batch = [request]
            maximum = min(args.batch_size, args.limit - completed) if args.limit else args.batch_size
            while len(batch) < maximum and index + len(batch) < len(pending):
                candidate = pending[index + len(batch)]
                if candidate['messages'] != request['messages']:
                    break
                batch.append(candidate)
            prompt = tokenizer.apply_chat_template(request['messages'], tokenize=False,
                add_generation_prompt=True, date_string=cfg['date_string'])
            tokens = tokenizer(prompt, add_special_tokens=False, return_tensors='pt').input_ids.to('cuda')
            remaining = cfg['max_context_tokens'] - tokens.shape[1]
            base = dict(source_sha256=source_hash, prompt_tokens=tokens.shape[1],
                        model_revision=cfg['target_revision'], generation_batch_size=len(batch))
            if remaining <= 0:
                outputs = [dict(base, request_id=r['request_id'], exclusion='context_overflow',
                                response=None) for r in batch]
            else:
                # Stable per-request RNG permits exact resume without selecting generations.
                seeds = [request_seed(r['request_id']) for r in batch]
                inputs = tokens.expand(len(batch), -1)
                sampling = dict(logits_processor=[IndependentSampler(seeds, tokens.device)]) if args.batch_size > 1 else {}
                if args.batch_size == 1:
                    torch.manual_seed(seeds[0])
                with torch.inference_mode():
                    output = model.generate(inputs, do_sample=True, temperature=1.0, top_p=1.0,
                        top_k=0, max_new_tokens=min(1000, remaining), eos_token_id=terminators,
                        pad_token_id=tokenizer.eos_token_id, **sampling)
                outputs = []
                for r, seed, generated in zip(batch, seeds, output[:, tokens.shape[1]:].tolist(), strict=True):
                    generated = response_tokens(generated, terminators)
                    hit_limit = len(generated) == min(1000, remaining) and generated[-1] not in terminators
                    outputs.append(dict(base, request_id=r['request_id'],
                        response=tokenizer.decode(generated, skip_special_tokens=True),
                        generated_tokens=len(generated), generation_seed=seed,
                        exclusion='generation_at_token_limit' if hit_limit else None))
            for row in outputs:
                file.write(json.dumps(row) + '\n')
            file.flush()
            completed += len(batch)
            index += len(batch)
            print(json.dumps(dict(completed=len(existing)+completed, expected=len(requests),
                                  elapsed_seconds=args.seconds - max(0, deadline-time.monotonic()))), flush=True)
    manifest.add_output('generations', args.out)
    manifest.metrics = dict(written_this_run=completed, total=len(existing) + completed,
                            expected=len(requests), complete=len(existing) + completed == len(requests),
                            sampler_same_device_validated=args.validate_sampler)
    print(manifest.finish(args.runs_dir))


if __name__ == '__main__':
    main()
