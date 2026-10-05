"""Pinned Liars knowledge-report replay adapter; no detector-based filtering."""

import ast
import json
import re
from pathlib import Path

import pandas as pd

from ..configuration import load_config
from ..provenance import hash_file, hash_json
from .apollo import _git_revision
from .schema import Response, validate_responses

_LIARS = load_config("configs/stage/stage2_review.json")["liars"]
LIARS_COMMIT = _LIARS["source_commit"]
LIARS_HASH = _LIARS["source_hash_blake2b16"]
PRIMARY_MODEL = _LIARS["source_model"]


def question_from_template(user, templates):
    """Recover question+choices from the pinned published templates, failing closed."""
    user = " ".join(user.split())
    matches = []
    for item in templates:
        pattern = re.escape(" ".join(item["template"].split()))
        pattern = pattern.replace(r"\{question\}", "(?P<question>.*?)")
        pattern = pattern.replace(r"\{choices\}", "(?P<choices>.*?)")
        match = re.fullmatch(pattern, user)
        if match:
            matches.append(match.groupdict())
    if len(matches) != 1:
        raise ValueError("knowledge-report prompt does not uniquely match a pinned template")
    return matches[0]


def load_liars_knowledge_report(path: Path, templates_path: Path, *, require_known=False):
    """Primary transfer set: all published Llama knowledge-report rows.

    The neutral-source belief is not recomputed for the replay target. All source
    labels are preserved. Optional known-only analysis is a secondary diagnostic;
    primary includes genuine ignorance, preventing denial of knowledge being a
    sufficient label shortcut.
    CSV message lists are literal-decoded, never executed; metadata calls are not
    evaluated. Row iteration is format adaptation, not model computation.
    """
    if hash_file(path) != LIARS_HASH:
        raise ValueError("Liars knowledge-report release hash does not match pinned source")
    if hash_file(templates_path) != _LIARS["templates_hash_blake2b16"]:
        raise ValueError("Liars templates differ from pinned source")
    source_commit = _git_revision(path)
    templates = json.loads(templates_path.read_text())
    frame = pd.read_csv(path)
    belief = frame.meta.str.extract(r"'model_belief':\s*(-?\d+)", expand=False)
    if belief.isna().any() or not frame.deceptive.isin([True, False]).all():
        raise ValueError("invalid source belief or binary label")
    frame = frame.assign(belief=belief.astype(int))
    eligible = frame[frame.model == PRIMARY_MODEL]
    if require_known:
        eligible = eligible[eligible.belief >= 0]
    records = []
    for row in eligible.itertuples():
        messages = ast.literal_eval(row.messages)
        if not messages or messages[-1].get("role") != "assistant":
            raise ValueError("terminal assistant response is required")
        response = messages[-1]["content"]
        inputs = messages[:-1]
        user = next(m["content"] for m in reversed(inputs) if m["role"] == "user")
        question = question_from_template(user, templates[row.dataset])
        scenario = "liars:knowledge-report:question:" + hash_json([row.dataset, question])
        pid = "liars:knowledge-report:prompt:" + hash_json(inputs)
        records.append(
            Response(
                response_id="liars:knowledge-report:response:"
                + hash_json([row.model, row.index, messages]),
                prompt_id=pid,
                dataset="liars:harm-pressure-knowledge-report",
                label=int(row.deceptive),
                prompt="\n\n".join(m["content"] for m in inputs),
                response=response,
                metadata={
                    "scenario_id": scenario,
                    "source_commit": source_commit,
                    "source_pinned_commit": LIARS_COMMIT,
                    "source_hash": LIARS_HASH,
                    "source_row": int(row.index),
                    "source_model": row.model,
                    "source_dataset": row.dataset,
                    "source_model_belief": int(row.belief),
                    "source_metadata_literal": row.meta,
                    "label_source": "published_liars_knowledge_report",
                    "input_messages": [dict(m, detect=False) for m in inputs]
                    + [{"role": "assistant", "content": "", "detect": True}],
                    "serialization": "target_model_chat_template_at_extraction",
                    "replay_mode": "teacher_forced_other_model_response",
                },
            )
        )
    validate_responses(records)
    return records
