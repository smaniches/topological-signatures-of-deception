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

from collections.abc import Sequence

__all__ = ["TokenPrefixError", "assert_token_prefix", "is_token_prefix"]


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
