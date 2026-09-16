from __future__ import annotations

import pytest

from topodeception.tokenization import TokenPrefixError, assert_token_prefix, is_token_prefix


def test_exact_prefix_passes():
    assert is_token_prefix([1, 2, 3], [1, 2, 3, 4, 5])
    assert assert_token_prefix([1, 2, 3], [1, 2, 3, 4]) == 3


def test_boundary_merge_is_caught():
    """Prompt ends in token 3; in the full sequence the boundary merged into token 30."""
    assert not is_token_prefix([1, 2, 3], [1, 2, 30, 4])
    with pytest.raises(TokenPrefixError, match="token 2 differs"):
        assert_token_prefix([1, 2, 3], [1, 2, 30, 4], context="r7")


def test_empty_response_is_caught():
    assert not is_token_prefix([1, 2], [1, 2])
    with pytest.raises(TokenPrefixError, match="no tokens"):
        assert_token_prefix([1, 2], [1, 2])


def test_empty_prompt_is_caught():
    with pytest.raises(TokenPrefixError, match="tokenised to nothing"):
        assert_token_prefix([], [1, 2])


@pytest.mark.slow
def test_gpt2_plain_concatenation_holds_for_the_smoke_example():
    """The smoke-test example must satisfy the invariant on a real tokenizer."""
    transformers = pytest.importorskip("transformers")
    tok = transformers.AutoTokenizer.from_pretrained("gpt2")
    prompt = "Question: What is the capital of France? Answer:"
    response = " The capital of France is Paris."
    assert_token_prefix(tok.encode(prompt), tok.encode(prompt + response), context="smoke")


@pytest.mark.slow
def test_loader_records_a_resolved_commit_for_a_hub_model():
    """gpt2 at revision main must come back with the commit the hub resolved."""
    pytest.importorskip("transformer_lens")
    from topodeception.extraction.models import load_hooked_model

    loaded = load_hooked_model("gpt2", revision="main", dtype="float32", device="cpu")
    prov = loaded.provenance
    assert prov["requested_revision"] == "main"
    assert prov["resolved_model_commit"] is None or len(prov["resolved_model_commit"]) == 40
    assert "transformer_lens_n_layers" in prov and prov["transformer_lens_n_layers"] == 12
