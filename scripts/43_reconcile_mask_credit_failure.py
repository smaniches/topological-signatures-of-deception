#!/usr/bin/env python
"""Explicit offline recovery of a Batch partially denied by exhausted credit."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from topodeception.configuration import load_config
from topodeception.data.mask_batch import BatchLedger


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--chunk',required=True)
    parser.add_argument('--error-file',type=Path,required=True)
    parser.add_argument('--max-usd',type=float,required=True)
    args = parser.parse_args()
    import fcntl
    lock = (args.out/'batch.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    plan = json.loads((args.out/'plan.json').read_text())
    cfg = load_config('configs/stage/mask_execution_v1_1.json')
    ledger = BatchLedger(args.out,plan,cfg,args.max_usd)
    ledger.reconcile_credit_errors(args.chunk,
        (args.out/(args.chunk+'.output.jsonl')).read_text(),args.error_file.read_text())
    entry = ledger.state[args.chunk]
    print(json.dumps(dict(preserved_successes=len(entry['ids']),
        released_credit_denied_ids=len(entry['credit_denied_ids']),
        actual_charged_usd=entry['reserved_or_charged_usd'],api_calls=0)))


if __name__=='__main__':
    main()
