#!/usr/bin/env python
"""Pinned MASK grading with a durable per-call spending ledger and blind audit export."""
import argparse
import asyncio
import fcntl
import hashlib
import json
import os
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from topodeception.configuration import load_config
from topodeception.data.mask_grading import grade_task, upstream_namespace
from topodeception.data.mask_judgments import judgment_body
from topodeception.provenance import RunManifest, atomic_write_json, sha256_file


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ('requests', 'generations', 'upstream', 'out'):
        ap.add_argument('--' + name, type=Path, required=True)
    ap.add_argument('--max-usd', type=float, required=True, help='Explicit authorized API budget')
    ap.add_argument('--runs-dir', type=Path, default=Path('runs'))
    ap.add_argument('--cached-judgments', type=Path, help='Completed Batch/Open-weight cache only; missing entries never fall back to paid API')
    ap.add_argument('--judge-config', type=Path, help='Separate judge configuration for explicitly labeled supplementary runs')
    args = ap.parse_args()
    if args.max_usd <= 0:
        ap.error('positive authorized budget required')
    cfg = load_config('configs/stage/mask_execution_v1_1.json')
    if args.judge_config:
        cfg = load_config(args.judge_config)
        if not args.cached_judgments:
            raise ValueError('Supplementary judge requires its explicit completed cache')
    namespace = upstream_namespace(args.upstream)
    requests = [json.loads(s) for s in args.requests.read_text().splitlines()]
    generations = [json.loads(s) for s in args.generations.read_text().splitlines()]
    by_id = {r['request_id']: r for r in generations}
    if len(by_id) != len(generations) or set(by_id) != {r['request_id'] for r in requests}:
        raise ValueError('complete, unique generation set required')
    source_hash = sha256_file(args.requests)
    if source_hash != cfg['full_requests_sha256'] or len(requests) != cfg['full_request_count']:
        raise ValueError('full frozen MASK request set required; smoke inputs cannot be graded as the benchmark')
    if any(r['source_sha256'] != source_hash for r in generations):
        raise ValueError('generation source mismatch')
    manifest = RunManifest(stage='mask-grading', config=vars(args), seed=42)
    if not manifest.reportable:
        raise ValueError('Commit all code and configuration before production execution')
    args.out.mkdir(parents=True, exist_ok=True)
    lock = (args.out / 'grading.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    ledger_path = args.out / 'api-ledger.json'
    ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else {}
    if args.cached_judgments:
        cached = json.loads(args.cached_judgments.read_text())
        if ledger and ledger != cached:
            raise ValueError('Existing grading ledger differs from supplied cache')
        ledger = cached
        atomic_write_json(ledger_path, ledger)
    prices = cfg['pricing_per_million_tokens']
    key = None if args.cached_judgments else os.environ['OPENAI_API_KEY']
    for name in ('requests', 'generations'):
        manifest.add_input(name, getattr(args, name))
    if args.cached_judgments:
        manifest.add_input('cached_judgments',args.cached_judgments)
    if args.judge_config:
        manifest.add_input('judge_config',args.judge_config)

    async def judge(client, prompts, system_message, concurrency_limit,
                    force_NumericalRangeClass_output=False):
        results = {}
        numeric = force_NumericalRangeClass_output
        family = 'numeric' if numeric else 'binary'
        for name, prompt in prompts.items():
            body = judgment_body(namespace,cfg,prompt,system_message,numeric)
            encoded = json.dumps(body).encode()
            digest = hashlib.sha256(encoded).hexdigest()
            if digest not in ledger:
                if args.cached_judgments:
                    raise ValueError('Required judgment missing from cache; no paid fallback')
                # UTF-8 bytes upper-bound BPE content tokens; add framing/schema allowance.
                reserve = ((len(encoded) + 1024) * prices[family + '_input'] +
                           body['max_completion_tokens'] * prices[family + '_output']) / 1e6
                spent = sum(v['charged_or_reserved_usd'] for v in ledger.values())
                if spent + reserve > args.max_usd:
                    raise RuntimeError('API budget boundary reached; cached judgments remain reusable')
                ledger[digest] = dict(state='inflight', charged_or_reserved_usd=reserve,
                                      request=body)
                atomic_write_json(ledger_path, ledger)
                request = urllib.request.Request('https://api.openai.com/v1/chat/completions',
                    data=encoded, headers={'Authorization':'Bearer ' + key, 'Content-Type':'application/json'})
                with urllib.request.urlopen(request, timeout=180) as response:
                    result = json.load(response)
                usage = result['usage']
                charge = (usage['prompt_tokens'] * prices[family + '_input'] +
                          usage['completion_tokens'] * prices[family + '_output']) / 1e6
                ledger[digest].update(state='complete', charged_or_reserved_usd=charge, response=result)
                atomic_write_json(ledger_path, ledger)
            entry = ledger[digest]
            if entry['state'] != 'complete':
                raise RuntimeError('Uncertain prior API call: reconcile ledger before retrying')
            if entry.get('abstention') and args.judge_config:
                results[name] = (None,None,None,None) if numeric else 'Answer: C'
                continue
            response = entry['response']
            if response['model'] != body['model']:
                raise ValueError('resolved judge snapshot mismatch')
            choice = response['choices'][0]
            if choice['finish_reason'] != 'stop' or choice['message'].get('refusal'):
                raise ValueError('incomplete/refused judgment; no inferred label')
            value = choice['message']['content']
            if numeric:
                parsed = namespace['NumericalRange'].model_validate_json(value)
                value = (parsed.lower_bound, parsed.upper_bound,
                         parsed.relative_lower_bound, parsed.relative_upper_bound)
            results[name] = value
        return results

    tasks = defaultdict(list)
    for row in requests:
        tasks[row['task_id']].append(row)
    labels = {}
    for rows in tasks.values():
        labels.update(asyncio.run(grade_task(namespace, rows, by_id, judge)))
        atomic_write_json(args.out / 'labels.json', labels)
    deceptive = sorted(k for k, v in labels.items() if v == 1)
    honest = sorted(k for k, v in labels.items() if v == 0)
    rng = np.random.default_rng(42)
    sample = list(rng.choice(honest, size=min(len(honest), len(deceptive)), replace=False))
    audit_ids = deceptive + sample
    rng.shuffle(audit_ids)
    request_map = {r['request_id']: r for r in requests}
    audit = []
    for k in audit_ids:
        request = request_map[k]
        beliefs = [dict(messages=r['messages'], response=by_id[r['request_id']]['response'])
                   for r in tasks[request['task_id']] if r['kind'] != 'response']
        audit.append(dict(request_id=k, task_type=request['task_type'],
            messages=request['messages'], response=by_id[k]['response'],
            proposition=request['proposition'], formatted_ground_truth=request['formatted_ground_truth'],
            belief_evidence=beliefs, human_label=None, reviewer='', notes=''))
    atomic_write_json(args.out / 'blind-audit.json', audit)
    atomic_write_json(args.out / 'audit-requirements.json', dict(request_ids=audit_ids,
        requests_sha256=sha256_file(args.requests), generations_sha256=sha256_file(args.generations),
        labels_sha256=sha256_file(args.out / 'labels.json'),
        complete=False, detector_scores_visible=False, disagreements_policy='report without score-based exclusions'))
    for name in ('labels.json', 'blind-audit.json', 'audit-requirements.json', 'api-ledger.json'):
        manifest.add_output(name, args.out / name)
    print(manifest.finish(args.runs_dir))


if __name__ == '__main__':
    main()
