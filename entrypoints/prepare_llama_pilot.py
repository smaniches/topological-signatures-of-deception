"""Build a source snapshot for review without contacting or starting RunPod."""

import argparse
import json

from topodeception.experiments.pilot import package_pilot

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--apollo-root", required=True)
    parser.add_argument("--rewardhack-root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--mode", choices=["pilot", "full"], required=True)
    parser.add_argument("--hardware", choices=["rtx_pro_6000", "a100_sxm", "a100_pcie"], required=True)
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
            ),
            indent=2,
        )
    )
