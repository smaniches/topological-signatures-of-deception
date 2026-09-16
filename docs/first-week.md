# Week 1 checklist

In order. Each line is done when the artefact next to it exists in the repository.

| # | Task | Done when |
|---|---|---|
| 1 | Environment on your machine | `make setup-cpu && make test && make smoke` all green, output posted in the channel |
| 2 | RunPod pod up, volume attached | `make test` and `make smoke` green on the pod too, `nvidia-smi` posted |
| 3 | Model compatibility audit, both candidates | two manifests in `runs/model-audit/`, and a paragraph saying which model and why |
| 4 | Apollo data audit | the five questions in `src/topodeception/data/apollo.py` answered in writing, then `load_apollo` implemented |
| 5 | The split | `configs/split.json` and its manifest committed; the hash quoted in the channel |
| 6 | Read the persistence material | you can say in your own words what MTop-Div measures, and why the prompt block is zeroed |

Two things to resist in week 1. Do not start Track A before the probe baseline reproduces
on a defensible split: an unexplained topological number is worth less than no number.
Do not widen the scope if the week goes quickly; the reward for finishing early is starting
Track A early.

## What good looks like by Friday

`make smoke` passes on both machines, the model is chosen with a memory number behind the
choice, the split exists with a hash, and the Apollo adapter either works or has a written
list of exactly what is blocking it.
