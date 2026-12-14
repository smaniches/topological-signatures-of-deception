"""Inspect saved progress and GPU health for the running Llama experiment."""

import argparse

from topodeception.experiments.pilot_launch import inspect_run

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--run", required=True, help="local launch.json written by the launch driver")
print(inspect_run(parser.parse_args().run))
