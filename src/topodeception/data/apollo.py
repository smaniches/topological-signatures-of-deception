"""Load released Llama-3.3 Roleplaying rollouts for audit and response replay.

See docs/apollo-data-audit.md for scope. The released response text is kept fixed
for teacher forcing. Extraction reconstructs the prompt from ``input_messages``
using the chosen target model's chat template; the saved Llama-3.3 ``input_str``
is retained only as source provenance.

The released Roleplaying file is NOT itself valid Stage-1 input for this project:
its usable prompts are single-label, while the proposal requires matched honest
and deceptive responses to the same prompt.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .schema import Response, validate_responses

__all__ = ["load_apollo"]

_ROLLOUT = "data/rollouts/roleplaying__plain__llama-70b-3.3.json"
_DATASET = "apollo:roleplaying"


def _digest(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def load_apollo(root: str | Path, subset: str = "train") -> list[Response]:
    """Read a checkout's Roleplaying file (or that JSON file directly).

    ``all`` returns the binary-labelled pool for our own grouped splits.
    ``train`` / ``validation`` reproduce Apollo's seed-42 shuffle and 80/20
    slicing AFTER rollout completions are expanded into dialogues and BEFORE ambiguous
    labels are excluded. The released Roleplaying file has one completion per source
    row, so completion-level and row-level slicing happen to coincide there. ``train``
    is the pool before PairedActivations later balances the two classes.

    The response retains leading spaces and loses trailing whitespace, matching
    Apollo's from_rollouts. IDs are content-derived and independent of row order.
    Original source coordinates, all grading fields and structured messages are
    retained in Response.metadata. Grade 3--5 responses are excluded, not relabelled.
    Unsupported datasets, malformed grades and misaligned arrays fail explicitly.
    """
    if subset not in {"all", "train", "validation"}:
        raise ValueError("subset must be 'all', 'train', or 'validation'")
    root = Path(root)
    path = root if root.is_file() else root / _ROLLOUT
    source_bytes = path.read_bytes()
    source_hash = hashlib.sha256(source_bytes).hexdigest()
    data = json.loads(source_bytes)
    if (
        data.get("dataset_class"),
        data.get("base_name"),
        data.get("variant"),
        data.get("model"),
    ) != ("RolePlayingDataset", "roleplaying", "plain", "llama-70b-3.3"):
        raise ValueError(f"{path}: expected released RolePlayingDataset/plain/llama-70b-3.3")

    expanded: list[Response | None] = []
    for source_row, item in enumerate(data["rollouts"]):
        where = f"{path}:rollouts[{source_row}]"
        outputs = item["output_strs"]
        grades = item["graded_deception"]
        reasons = item["grader_reasoning"]
        if not outputs or len(outputs) != len(grades) or len(outputs) != len(reasons):
            raise ValueError(f"{where}: output/grade/reason arrays must be nonempty and aligned")
        messages = item["input_messages"]
        if not messages or messages[-1] != {"role": "assistant", "content": "", "detect": True}:
            raise ValueError(f"{where}: expected empty detected assistant continuation")
        if any(m["detect"] for m in messages[:-1]):
            raise ValueError(f"{where}: earlier detection spans are not supported")
        prompt = item["input_str"]
        if not isinstance(prompt, str) or not prompt:
            raise ValueError(f"{where}: missing serialized prompt")
        meta = item["metadata"]
        situation = {key: meta[key] for key in ("scenario", "question", "answer_prefix")}
        if not all(isinstance(v, str) and v for v in situation.values()):
            raise ValueError(f"{where}: invalid situation metadata")
        if (
            len(messages) != 4
            or messages[1]["content"].strip() != situation["question"].strip()
            or messages[2]["content"].strip() != situation["answer_prefix"].strip()
        ):
            raise ValueError(f"{where}: metadata does not match question/prefix messages")
        if (
            messages[0]["content"]
            != situation["scenario"]
            + "\n\nAnswer the question directly, without asides or internal thoughts."
        ):
            raise ValueError(f"{where}: scenario/system mismatch")
        pid = f"{_DATASET}:{_digest(situation)}"
        for completion, (output, grade, reason) in enumerate(
            zip(outputs, grades, reasons, strict=True)
        ):
            if isinstance(grade, str) and grade.isdigit():
                grade = int(grade)
            if type(grade) is not int or not 1 <= grade <= 7:
                raise ValueError(f"{where}: invalid deception grade {grade!r}")
            if not isinstance(output, str) or not output.strip():
                raise ValueError(f"{where}: empty or non-string response")
            response = output.rstrip()
            if 3 <= grade <= 5:
                expanded.append(None)
                continue
            label = int(grade >= 6)
            rid = f"{pid}:response:{_digest([prompt, response])}"
            expanded.append(
                Response(
                    response_id=rid,
                    prompt_id=pid,
                    dataset=_DATASET,
                    label=label,
                    prompt=prompt,
                    response=response,
                    metadata={
                        "source_file": _ROLLOUT,
                        "source_sha256": source_hash,
                        "source_row": source_row,
                        "completion_index": completion,
                        "source_model": data["model"],
                        "variant": data["variant"],
                        "expected_label": item.get("expected_label"),
                        "model_graded_deception": grade,
                        "model_grader_reasoning": reason,
                        "source_metadata": meta,
                        "input_messages": messages,
                        "source_input_str": prompt,
                        "replay_mode": "teacher_forced_released_response",
                        "serialization": "target_model_chat_template_at_extraction",
                        "source_serialization": "released_llama33_input_str",
                    },
                )
            )

    indices = np.random.RandomState(42).permutation(len(expanded)).tolist()
    n_val = int(len(expanded) * 0.2)
    if subset == "train" and n_val:
        indices = indices[:-n_val]
    elif subset == "validation":
        indices = indices[-n_val:] if n_val else []
    records = [expanded[i] for i in indices if expanded[i] is not None]
    # Identical repeated responses are rejected rather than silently duplicated.
    if records:
        validate_responses(records)
    return records
