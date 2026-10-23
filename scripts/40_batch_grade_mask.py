#!/usr/bin/env python
"""Plan pinned judgments, submit budget-reserved Batch jobs, then aggregate offline."""
import argparse
import fcntl
import hashlib
import http.client
import json
import os
import subprocess
import sys
import time
import urllib.error
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from topodeception.configuration import load_config
from topodeception.data.mask_batch import BatchLedger, OpenAIBatchHTTP
from topodeception.data.mask_grading import upstream_namespace
from topodeception.data.mask_judgments import (
    batch_reservation,
    completed_task_snapshot,
    plan_judgments,
)
from topodeception.provenance import RunManifest, atomic_write_json, sha256_file


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ('requests','generations','upstream','out'):
        ap.add_argument('--'+name,type=Path,required=True)
    ap.add_argument('--max-usd',type=float,required=True)
    ap.add_argument('--runs-dir',type=Path,default=Path('runs'))
    ap.add_argument('--chunk-size',type=int,default=5000)
    ap.add_argument('--poll-seconds',type=int,default=120)
    ap.add_argument('--queued-prompt-token-bound',type=int,default=1000000)
    ap.add_argument('--plan-only',action='store_true')
    ap.add_argument('--stream',action='store_true',help='Grade only completed tasks while generation appends')
    ap.add_argument('--generation-verified',type=Path,help='Collector completeness/hash gate required for final streaming aggregation')
    args = ap.parse_args()
    if args.stream and args.generation_verified is None:
        ap.error('--stream requires --generation-verified')
    if args.max_usd<=0 or args.chunk_size<1 or args.poll_seconds<1 or args.queued_prompt_token_bound<1:
        ap.error('positive budget, chunk size and polling interval required')
    cfg = load_config('configs/stage/mask_execution_v1_1.json')
    ns = upstream_namespace(args.upstream)
    requests = [json.loads(x) for x in args.requests.read_text().splitlines()]
    if len(requests)!=cfg['full_request_count'] or sha256_file(args.requests)!=cfg['full_requests_sha256']:
        raise ValueError('Full frozen MASK requests required')
    manifest = RunManifest(stage='mask-batch-grading',config=vars(args),seed=42)
    if not manifest.reportable:
        raise ValueError('Commit code before paid execution')
    args.out.mkdir(parents=True,exist_ok=True)
    lock = (args.out/'batch.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    binding = dict(requests=sha256_file(args.requests),generations=None if args.stream else sha256_file(args.generations),
                   judge_config=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest())
    binding_path = args.out/'binding.json'
    if binding_path.exists() and json.loads(binding_path.read_text())!=binding:
        raise ValueError('Batch inputs/configuration changed on resume')
    atomic_write_json(binding_path,binding)
    plan_path = args.out/'plan.json'
    plan = json.loads(plan_path.read_text()) if plan_path.exists() else {}
    observed_path = args.out/'observed-generations.json'
    previous = json.loads(observed_path.read_text()) if observed_path.exists() else {}
    ledger = None
    api = None
    while True:
        content = args.generations.read_bytes()
        ready, by_id, fingerprints, complete_tasks = completed_task_snapshot(
            requests,content,cfg['full_requests_sha256'],previous)
        complete_generations = len(fingerprints)==len(requests) and content.endswith(b'\n')
        if not args.stream and not complete_generations:
            raise ValueError('Complete unique generation membership required')
        next_plan = plan_judgments(ns,cfg,ready,by_id)
        if any(next_plan.get(rid)!=body for rid,body in plan.items()):
            raise ValueError('Previously planned judgment changed or disappeared')
        plan = next_plan
        atomic_write_json(observed_path,fingerprints)
        previous = fingerprints
        atomic_write_json(plan_path,plan)
        atomic_write_json(args.out/'plan-summary.json',dict(unique_calls=len(plan),
            complete_tasks=complete_tasks,generated_rows=len(fingerprints),
            complete_generations=complete_generations,
            conservative_all_calls_reservation_usd=sum(batch_reservation(b,cfg) for b in plan.values()),
            primary_judge_snapshots=sorted({b['model'] for b in plan.values()}),transport='batch'))
        if args.plan_only:
            return
        if ledger is None:
            ledger = BatchLedger(args.out,plan,cfg,args.max_usd)
            api = OpenAIBatchHTTP(os.environ['OPENAI_API_KEY'])
        ledger.plan = plan
        for chunk,entry in list(ledger.state.items()):
            if entry['state'] in ('reserved','uploaded','creating'):
                ledger.submit(chunk,api)
        ledger.poll(api)
        pending = [rid for rid in plan if rid not in ledger.owners and rid not in ledger.cache]
        submitted = False
        for model in sorted({plan[r]['model'] for r in pending}):
            observed = [e['observed_prompt_token_limit'] for e in ledger.state.values()
                        if e.get('model')==model and 'observed_prompt_token_limit' in e]
            queue_limit = min([args.queued_prompt_token_bound,*observed])
            occupied = sum(e.get('prompt_token_bound',0) for e in ledger.state.values()
                           if e.get('model')==model and e['state'] not in ('complete','rejected_before_execution'))
            group = [r for r in pending if plan[r]['model']==model]
            while group:
                ids,cost,queued = [],0.,0
                for rid in group[:args.chunk_size]:
                    reserve = batch_reservation(plan[rid],cfg)
                    prompt_bound = len(json.dumps(plan[rid]).encode())+1024
                    if ledger.committed_usd+cost+reserve>args.max_usd or occupied+queued+prompt_bound>queue_limit:
                        break
                    ids.append(rid)
                    cost += reserve
                    queued += prompt_bound
                if not ids:
                    break
                chunk = hashlib.sha256(''.join(ids).encode()).hexdigest()[:24]+'-'+str(len(ledger.state))
                if not ledger.reserve(chunk,ids):
                    break
                ledger.submit(chunk,api)
                submitted = True
                occupied += queued
                group = group[len(ids):]
        active = any(e['state'] not in ('complete','rejected_before_execution') for e in ledger.state.values())
        atomic_write_json(args.out/'progress.json',dict(complete_calls=len(ledger.cache),
            expected_calls=len(plan),complete_tasks=complete_tasks,generated_rows=len(fingerprints),
            complete_generations=complete_generations,reserved_or_charged_usd=ledger.committed_usd,
            batch_ids=[e.get('batch_id') for e in ledger.state.values()]))
        if not active and not submitted and len(ledger.cache)<len(plan):
            raise RuntimeError('Remaining budget or queue capacity insufficient; no synchronous fallback')
        verified = complete_generations
        if args.stream:
            verified = False
            if args.generation_verified.exists():
                gate = json.loads(args.generation_verified.read_text())
                verified = (gate.get('complete') is True and gate.get('count')==len(requests)
                    and gate.get('source_sha256')==cfg['full_requests_sha256']
                    and gate.get('sha256')==hashlib.sha256(content).hexdigest())
                if not verified:
                    raise ValueError('Final generation verification gate mismatch')
        if verified and len(ledger.cache)==len(plan):
            break
        time.sleep(args.poll_seconds)
    command = [sys.executable,'scripts/27_grade_mask.py','--requests',str(args.requests),
        '--generations',str(args.generations),'--upstream',str(args.upstream),
        '--out',str(args.out/'aggregation'),'--max-usd',str(args.max_usd),
        '--cached-judgments',str(ledger.cache_path),'--runs-dir',str(args.runs_dir)]
    subprocess.run(command,check=True)
    manifest.add_input('requests',args.requests)
    manifest.add_input('generations',args.generations)
    manifest.add_output('batch_ledger',ledger.path)
    manifest.add_output('cached_judgments',ledger.cache_path)
    manifest.metrics = dict(unique_calls=len(plan),charged_usd=ledger.committed_usd,
                            transport='batch',human_audit_complete=False)
    print(manifest.finish(args.runs_dir))


if __name__=='__main__':
    # Resume durable identities after transport failures; never reroll a paid call.
    for attempt in range(4):
        try:
            main()
            break
        except urllib.error.HTTPError as error:
            if error.code not in (429,500,502,503,504) or attempt==3:
                raise
            print('Transient HTTP transport failure; resume existing ledger',flush=True)
        except (urllib.error.URLError,http.client.RemoteDisconnected,TimeoutError,ConnectionError):
            if attempt==3:
                raise
            print('Transient connection failure; resume existing ledger',flush=True)
        time.sleep(15*(attempt+1))
