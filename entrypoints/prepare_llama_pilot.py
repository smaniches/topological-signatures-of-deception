"""Build a source snapshot for review without contacting or starting RunPod."""

import argparse
import json

from topodeception.experiments.pilot import HARDWARE, MODES, package_pilot

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--apollo-root", required=True)
    parser.add_argument("--rewardhack-root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--mode", choices=sorted(MODES), required=True)
    parser.add_argument("--hardware", choices=sorted(HARDWARE), required=True)
    parser.add_argument(
        "--reuse-plan",
        help="existing plan directory, for an extraction rerun on its saved generations",
    )
    parser.add_argument("--transfer-inputs")
    args = parser.parse_args()
    print(
        json.dumps(
            package_pilot(
                args.config,
                args.apollo_root,
                args.rewardhack_root,
                args.out,
                args.mode,
                args.hardware,
                reuse_plan=args.reuse_plan,
                transfer_inputs=args.transfer_inputs,
            ),
            indent=2,
        )
    )
