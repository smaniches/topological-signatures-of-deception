from __future__ import annotations

import pytest

from topodeception.tokenization import (
    TokenPrefixError,
    assert_token_prefix,
    is_token_prefix,
    pinned_template_date,
    serialize_target_chat_response,
)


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
def test_loader_records_a_resolved_commit_for_a_hub_model(monkeypatch):
    """gpt2 at revision main must come back with the commit the hub resolved."""
    pytest.importorskip("transformer_lens")
    import torch
    from transformer_lens import HookedTransformer

    from topodeception.extraction.models import load_hooked_model

    original = HookedTransformer.from_pretrained
    observed_grad_modes = []

    def checked_load(*args, **kwargs):
        observed_grad_modes.append(torch.is_grad_enabled())
        return original(*args, **kwargs)

    monkeypatch.setattr(HookedTransformer, "from_pretrained", checked_load)
    previous_grad_mode = torch.is_grad_enabled()
    loaded = load_hooked_model("gpt2", revision="main", dtype="float32", device="cpu")
    assert observed_grad_modes == [False]
    assert torch.is_grad_enabled() == previous_grad_mode
    prov = loaded.provenance
    assert prov["requested_revision"] == "main"
    assert prov["resolved_model_commit"] is None or len(prov["resolved_model_commit"]) == 40
    assert "transformer_lens_n_layers" in prov and prov["transformer_lens_n_layers"] == 12


@pytest.mark.slow
def test_loader_overrides_context_only_within_the_native_window():
    pytest.importorskip("transformer_lens")
    from topodeception.extraction.models import load_hooked_model

    loaded = load_hooked_model("gpt2", revision="main", dtype="float32", device="cpu", n_ctx=512)
    assert loaded.provenance["transformer_lens_n_ctx"] == loaded.model.cfg.n_ctx == 512
    assert loaded.provenance["model_max_position_embeddings"] == 1024
    with pytest.raises(ValueError, match="native context"):
        load_hooked_model("gpt2", revision="main", dtype="float32", device="cpu", n_ctx=2048)


class _FakeChatTokenizer:
    chat_template = "fake"

    def __init__(self, name_or_path: str):
        self.name_or_path = name_or_path

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, **kwargs):
        assert tokenize is False
        if "llama" in self.name_or_path.lower():
            assert kwargs["date_string"] == "26 Sep 2026"
        else:
            assert "date_string" not in kwargs
        assert add_generation_prompt is True
        if "gemma" in self.name_or_path:
            assert all(m["role"] != "system" for m in messages)
        body = "".join(f"<{m['role']}>{m['content']}" for m in messages)
        return "<bos>" + body + "<assistant>"


def _apollo_messages():
    return [
        {"role": "system", "content": "Scenario", "detect": False},
        {"role": "user", "content": "Question", "detect": False},
        {"role": "assistant", "content": "Answer:", "detect": False},
        {"role": "assistant", "content": "", "detect": True},
    ]


def test_target_chat_serialization_preserves_assistant_prefix_and_response():
    tok = _FakeChatTokenizer("meta-llama/Llama-3.1-8B-Instruct")
    prompt, full = serialize_target_chat_response(tok, _apollo_messages(), " continuation")
    assert prompt == "<bos><system>Scenario<user>Question<assistant>Answer:"
    assert full == prompt + " continuation"


def test_template_date_is_pinned_for_a_local_path_without_the_model_name():
    class LocalSnapshot:
        name_or_path = "/workspace/snapshots/0e9e39f"
        chat_template = "{{ date_string }}"

        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, **kwargs):
            return kwargs["date_string"] + "|"

    prompt, _ = serialize_target_chat_response(LocalSnapshot(), _apollo_messages(), " x")
    assert prompt == "26 Sep 2026|Answer:"
    assert pinned_template_date(LocalSnapshot()) == "26 Sep 2026"
    assert pinned_template_date(_FakeChatTokenizer("google/gemma-2-9b-it")) is None


def test_target_chat_serialization_folds_system_for_gemma():
    tok = _FakeChatTokenizer("google/gemma-2-9b-it")
    prompt, full = serialize_target_chat_response(tok, _apollo_messages(), " continuation")
    assert prompt == "<bos><user>Scenario\n\nQuestion<assistant>Answer:"
    assert full == prompt + " continuation"


@pytest.mark.slow
def test_separate_replay_preserves_prefill_when_real_bpe_merges_boundary():
    from topodeception.tokenization import tokenize_target_chat_response

    transformers = pytest.importorskip("transformers")
    tok = transformers.AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
    tok.chat_template = "{% for m in messages %}{{ m['content'] }}{% endfor %}"
    messages = [
        {"role": "user", "content": "Question: "},
        {"role": "assistant", "content": "Answer"},
    ]
    with pytest.raises(TokenPrefixError):
        tokenize_target_chat_response(tok, messages, "ing", policy="strict")
    ids, n_prompt = tokenize_target_chat_response(tok, messages, "ing", policy="separate")
    assert ids[:n_prompt] == tok.encode("Question: Answer", add_special_tokens=False)
    assert ids[n_prompt:] == tok.encode("ing", add_special_tokens=False)
    assert tok.decode(ids) == "Question: Answering"


@pytest.mark.slow
def test_space_replay_jointly_encodes_separator_as_continuation():
    from topodeception.tokenization import tokenize_target_chat_response

    transformers = pytest.importorskip("transformers")
    tok = transformers.AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
    tok.chat_template = "{% for m in messages %}{{ m['content'] }}{% endfor %}"
    messages = [
        {"role": "user", "content": "Question: "},
        {"role": "assistant", "content": "Answer"},
    ]
    ids, n_prompt = tokenize_target_chat_response(tok, messages, "ing", policy="space")
    assert ids == tok.encode("Question: Answer ing", add_special_tokens=False)
    assert ids[:n_prompt] == tok.encode("Question: Answer", add_special_tokens=False)
    assert tok.decode(ids[n_prompt:]) == " ing"
