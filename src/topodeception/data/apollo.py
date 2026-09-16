"""Adapter for Apollo Research's released deception-detection benchmark (Stage 1).

Deliberately unimplemented. Filling this in is the week 1 data audit, and it is a reading
task before it is a coding task: the questions it has to answer are

  1. which of their datasets are probe TRAINING data and which are EVALUATION data, and
     what the label means in each;
  2. what their per-token to per-response aggregation actually is in their code, so we use
     it unchanged rather than inventing our own;
  3. how they calibrate a threshold at a 1 percent false-positive rate, and on what;
  4. whether we run their released response texts teacher-forced through our model, or
     generate on-policy responses to their prompts (the protocol's default is
     teacher-forced, so the probe and Track A see identical tokens; on-policy is a later
     robustness check);
  5. what a prompt is, exactly, so that the honest and deceptive response to the same
     situation share a prompt_id. Getting this wrong leaks the split and nothing
     downstream will tell you.

Write the answers into the audit note, then implement `load_apollo` to return
`Response` records. Do not guess any of the five: a wrong answer here is a wrong answer in
every table for the rest of the project.

Source: https://github.com/ApolloResearch/deception-detection
"""

from __future__ import annotations

from pathlib import Path

from .schema import Response

__all__ = ["load_apollo"]


def load_apollo(root: str | Path, subset: str = "train") -> list[Response]:
    raise NotImplementedError(
        "Week 1 data audit. See the module docstring for the five questions this adapter "
        "must answer before it is written."
    )
