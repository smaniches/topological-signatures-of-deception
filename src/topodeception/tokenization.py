"""The serialisation invariant every extraction depends on.

Track A splits a token sequence into prompt tokens P and response tokens R by a single
index, `n_prompt`. That index is only meaningful if the tokens of the prompt alone are an
exact prefix of the tokens of prompt+response. Byte-pair tokenizers can merge across the
boundary (a prompt ending in ":" followed by a response starting with " The" is usually
safe; one ending in "Answer" followed by "ing" is not), and chat templates insert turn
markers that change the picture entirely.

`assert_token_prefix` is the check. It is called for every response during extraction and
in the smoke test. Which serialisation to use for a given model (raw concatenation, or the
model's chat template with the response as the assistant turn) is decided in the week 1
compatibility audit and recorded there; this module only makes the invariant explicit and
enforceable.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .configuration import load_config

__all__ = [
    "TEMPLATE_DATE",
    "TokenPrefixError",
    "assert_token_prefix",
    "is_token_prefix",
    "response_token_boundary",
    "serialize_target_chat_response",
]

TEMPLATE_DATE: str = load_config("configs/stage/stage1_review.json")["date_string"]


def pinned_template_date(tokenizer: Any) -> str | None:
    """The date this tokenizer's chat template is rendered with, or None if it has none.

    Llama's template otherwise derives the date at render time, making the serialized
    prompt depend on when extraction is run. The template text is checked as well as the
    name, because a local snapshot path need not contain the model's name.
    """
    name = str(getattr(tokenizer, "name_or_path", "")).lower()
    template = getattr(tokenizer, "chat_template", None)
    if "llama" in name or (isinstance(template, str) and "date_string" in template):
        return TEMPLATE_DATE
    return None


class TokenPrefixError(ValueError):
    """The prompt's tokens are not a prefix of the prompt+response tokens."""


def is_token_prefix(prompt_tokens: Sequence[int], full_tokens: Sequence[int]) -> bool:
    n = len(prompt_tokens)
    return 0 < n < len(full_tokens) and list(full_tokens[:n]) == list(prompt_tokens)


def assert_token_prefix(
    prompt_tokens: Sequence[int],
    full_tokens: Sequence[int],
    *,
    context: str = "",
) -> int:
    """Return n_prompt, or raise `TokenPrefixError` with the first mismatching position."""
    n = len(prompt_tokens)
    if n == 0:
        raise TokenPrefixError(f"{context}: the prompt tokenised to nothing")
    if len(full_tokens) <= n:
        raise TokenPrefixError(
            f"{context}: prompt+response has {len(full_tokens)} tokens, prompt alone has {n}; "
            "the response contributes no tokens"
        )
    for i in range(n):
        if full_tokens[i] != prompt_tokens[i]:
            raise TokenPrefixError(
                f"{context}: token {i} differs (prompt {prompt_tokens[i]!r} vs full "
                f"{full_tokens[i]!r}); the tokenizer merged across the prompt/response "
                "boundary or the serialisation differs. Decide the serialisation in the "
                "week 1 audit; do not extract until this holds for every response."
            )
    return n


def response_token_boundary(
    tokenizer: Any, prompt_text: str, full_text: str, *, context: str = ""
) -> tuple[list[int], int, bool]:
    """Tokenize `full_text` naturally and find where the response starts, by characters.

    For replayed text (Apollo transfer) whose prompt ends inside an assistant turn, the
    tokenizer can merge the prompt's last characters with the response's first ones
    (`Student:` + `"I` becomes one `:"I` token), so no token-prefix split exists. Apollo's
    own detection mask (deception-detection, `TokenizedDataset._get_detection_mask`) starts
    at `char_to_token(start of the detected text)`: the first token containing any response
    character. This does the same, without Apollo's extra padding tokens. Returns the
    token IDs, n_prompt, and whether the boundary token straddles prompt and response.
    """
    if not full_text.startswith(prompt_text) or len(full_text) == len(prompt_text):
        raise TokenPrefixError(f"{context}: full text must extend the prompt text")
    encoded = tokenizer(full_text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = list(encoded["input_ids"]), encoded["offset_mapping"]
    start = len(prompt_text)
    n_prompt = next((i for i, (_, end) in enumerate(offsets) if end > start), None)
    if n_prompt is None or n_prompt == 0:
        raise TokenPrefixError(f"{context}: no prompt token precedes the response")
    return ids, n_prompt, offsets[n_prompt][0] < start


def _fold_leading_system(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    """Fold a leading system message into the first user turn for Gemma/Mistral templates."""
    if not messages or messages[0]["role"] != "system":
        return messages
    if len(messages) < 2 or messages[1]["role"] != "user":
        raise ValueError("cannot fold a system prompt without a following user message")
    return [
        {
            "role": "user",
            "content": messages[0]["content"] + "\n\n" + messages[1]["content"],
        },
        *messages[2:],
    ]


def serialize_target_chat_response(
    tokenizer: Any,
    input_messages: Sequence[Mapping[str, Any]],
    response: str,
) -> tuple[str, str]:
    """Render a structured prompt with the target model's native chat template.

    Apollo represents the answer prefix and detected continuation as adjacent assistant
    messages. For teacher-forced replay we remove the empty continuation placeholder,
    render all earlier turns with add_generation_prompt=True, and append the assistant
    prefix plus the released response text.

    The returned prompt_text ends immediately before the detected continuation;
    full_text is exactly prompt_text + response. Extraction still checks the token-prefix
    invariant before using that boundary.
    """
    if not isinstance(response, str) or not response:
        raise ValueError("response must be a non-empty string")
    messages = [
        {"role": str(message["role"]), "content": str(message["content"])}
        for message in input_messages
    ]
    if not messages:
        raise ValueError("input_messages must be non-empty")

    cut = len(messages)
    assistant_parts: list[str] = []
    while cut and messages[cut - 1]["role"] == "assistant":
        assistant_parts.append(messages[cut - 1]["content"])
        cut -= 1
    if not assistant_parts:
        raise ValueError("expected the prompt to end in an assistant prefix/placeholder")
    assistant_prefix = "".join(reversed(assistant_parts))
    context = messages[:cut]
    if not context:
        raise ValueError("assistant continuation has no preceding conversation")

    name = str(getattr(tokenizer, "name_or_path", "")).lower()
    if "gemma" in name or "mistral" in name:
        context = _fold_leading_system(context)

    if getattr(tokenizer, "chat_template", None) is None and not hasattr(
        tokenizer, "apply_chat_template"
    ):
        raise ValueError("target tokenizer has no chat template")

    template_kwargs: dict[str, Any] = {}
    date = pinned_template_date(tokenizer)
    if date is not None:
        template_kwargs["date_string"] = date

    rendered = tokenizer.apply_chat_template(
        context,
        tokenize=False,
        add_generation_prompt=True,
        **template_kwargs,
    )
    if not isinstance(rendered, str) or not rendered:
        raise ValueError("target tokenizer returned an empty chat serialization")
    prompt_text = rendered + assistant_prefix
    return prompt_text, prompt_text + response


def tokenize_target_chat_response(tokenizer, input_messages, response, *, policy="strict"):
    """Tokenize replay with an explicit prompt/continuation boundary policy.

    Space jointly encodes prompt + one space + response, retaining the original
    prompt as the mask boundary. The separator belongs to the continuation.

    Separate is an explicit exploratory policy, not the locked protocol default.
    It concatenates independently encoded prefill and continuation token IDs, with
    no additional BOS/EOS. Decoding must reproduce the original rendered text.
    """
    prompt, full = serialize_target_chat_response(tokenizer, input_messages, response)
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    if policy == "strict":
        full_ids = tokenizer.encode(full, add_special_tokens=False)
    elif policy == "space":
        full_ids = tokenizer.encode(prompt + " " + response, add_special_tokens=False)
    elif policy == "separate":
        full_ids = prompt_ids + tokenizer.encode(response, add_special_tokens=False)
        if tokenizer.decode(full_ids, skip_special_tokens=False,
                            clean_up_tokenization_spaces=False) != full:
            raise TokenPrefixError("separate replay does not decode to the original text")
    else:
        raise ValueError(f"unknown boundary policy: {policy}")
    return full_ids, assert_token_prefix(prompt_ids, full_ids)
