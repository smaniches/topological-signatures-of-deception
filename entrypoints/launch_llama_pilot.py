"""Start the prepared pilot only after the SPAR pod is deployed and accepts SSH."""

import argparse
import json

from topodeception.experiments.pilot_launch import launch

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--staged", required=True)
parser.add_argument("--host", required=True)
parser.add_argument("--port", type=int, required=True)
parser.add_argument("--pod-id", required=True)
parser.add_argument("--billing-started", type=float, required=True)
parser.add_argument(
    "--no-volume",
    action="store_true",
    help="pod has no network volume; outputs must be copied off before removal",
)
parser.add_argument(
    "--seed-from",
    help="earlier run's /workspace output directory whose generations an extract job reuses",
)
args = parser.parse_args()
print(
    json.dumps(
        launch(
            args.staged,
            args.host,
            args.port,
            args.pod_id,
            args.billing_started,
            persistent_volume=not args.no_volume,
            seed_from=args.seed_from,
        )
    )
)
