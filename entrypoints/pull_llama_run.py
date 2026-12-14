"""Keep a local copy of a running pod's outputs, for runs without a network volume.

Pulls every `--every` minutes until a pull taken after the job ended succeeds, then
exits 0. Exits 1 if the pod can no longer be reached for `--max-failures` pulls in a row,
or once the pod's removal time has passed without a final pull.
"""

import argparse
import json
import time
from pathlib import Path

from topodeception.experiments.pilot_launch import pull_run

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--run", required=True, help="connection record written at launch")
parser.add_argument("--dest", required=True, help="local directory for the copy")
parser.add_argument("--every", type=float, required=True, help="minutes between pulls")
parser.add_argument("--max-failures", type=int, required=True)
args = parser.parse_args()
removal_by = json.loads(Path(args.run).read_text())["removal_by"]
failures = 0
while time.time() < removal_by:
    try:
        done = pull_run(args.run, args.dest)
    except Exception as error:  # a dropped connection is retried, up to the limit
        failures += 1
        print(f"{time.strftime('%H:%M:%S')} pull failed ({failures}): {error}", flush=True)
        if failures >= args.max_failures:
            raise SystemExit(1) from error
    else:
        failures = 0
        print(f"{time.strftime('%H:%M:%S')} pulled; job ended: {done}", flush=True)
        if done:
            raise SystemExit(0)
    time.sleep(args.every * 60)
print("pod removal time passed without a final pull", flush=True)
raise SystemExit(1)
