"""Llama detection masks for the supplemental Apollo handoff.

The primary paired-construction space policy is unchanged. These records carry
explicit upstream spans, header padding and end-of-turn inclusion.
"""

from dataclasses import dataclass

import numpy as np

from ..tokenization import serialize_target_chat_response


@dataclass(frozen=True)
class MaskedReplay:
    ids: list[int]
    start: int
    end: int

    @property
    def detection_mask(self):
        mask = np.zeros(len(self.ids), dtype=bool)
        mask[self.start : self.end] = True
        return mask


def tokenize_apollo_response(tokenizer, record):
    """Render full context and response; use one shared contiguous P/R boundary.

    Later undetected fact tokens remain in the model input. Track A consumes only
    the causal attention square through `end`, while the probe selects start:end.
    """
    if "llama" not in tokenizer.name_or_path.lower():
        raise ValueError("supplemental Apollo padding is pinned to Llama")
    meta = record.metadata
    if not meta or "detection" not in meta:
        raise ValueError("Apollo record lacks detection-span metadata")
    span = meta["detection"]
    if not 0 <= span["start"] < span["end"] <= len(record.response):
        raise ValueError("invalid response character span")
    # Upstream strips context fragments, then merges adjacent same-role messages.
    messages = []
    for message in meta["input_messages"]:
        role, content = message["role"], message["content"].strip()
        if messages and messages[-1]["role"] == role:
            messages[-1]["content"] += content
        else:
            messages.append(dict(role=role, content=content))
    prompt, body = serialize_target_chat_response(tokenizer, messages, record.response)
    text = body + "<|eot_id|>"
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = encoded["offset_mapping"]

    def containing(position):
        matches = [i for i, (a, b) in enumerate(offsets) if a <= position < b]
        if not matches:
            raise ValueError(f"cannot map Apollo character boundary {position}")
        # Byte-level tokenizers can map several byte tokens to one Unicode character.
        # Match fast-tokenizer char_to_token: choose its first token.
        return matches[0]

    start = containing(len(prompt) + span["start"]) - span["left"]
    end = containing(len(prompt) + span["end"]) + span["right"]
    if not 1 <= start < end <= len(encoded["input_ids"]):
        raise ValueError("empty or out-of-range Apollo detection mask")
    return MaskedReplay(list(encoded["input_ids"]), start, end)
