"""End-to-end CPU smoke: real tiny TransformerLens forward pass, no downloads/GPU."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from transformer_lens import HookedTransformer, HookedTransformerConfig

from topodeception.data.schema import Response, write_jsonl
from topodeception.extraction.store import read_shard


class CharacterTokenizer:
    padding_side = "right"
    bos_token_id = 0
    eos_token_id = 1
    pad_token_id = 0
    name_or_path = "meta-llama/test-character-tokenizer"

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, **kw):
        assert kw["date_string"] == "26 Sep 2026"
        return "".join(f"<{m['role']}>{m['content']}" for m in messages) + "<assistant>"

    def __call__(self, text, **kw):
        return dict(
            input_ids=list(map(ord, text)), offset_mapping=[(i, i + 1) for i in range(len(text))]
        )


def script(name):
    path = Path(__file__).resolve().parents[1] / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.replace(".", "_"), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_real_cpu_forward_to_apollo_extraction(tmp_path, monkeypatch):
    model = HookedTransformer(
        HookedTransformerConfig(
            n_layers=1,
            d_model=8,
            n_heads=2,
            d_head=4,
            d_mlp=16,
            d_vocab=256,
            n_ctx=128,
            act_fn="relu",
            device="cpu",
            seed=42,
        )
    )
    model.tokenizer = CharacterTokenizer()
    records = []
    for i, response in enumerate(("A short answer.", "Another short answer.")):
        records.append(
            Response(
                f"c{i}",
                f"cp{i}",
                "apollo:alpaca",
                0,
                "Question",
                response,
                metadata=dict(
                    partition_role="calibration_only",
                    input_messages=[
                        dict(role="user", content="Question", detect=False),
                        dict(role="assistant", content="", detect=True),
                    ],
                    detection=dict(start=0, end=len(response), left=4, right=1),
                ),
            )
        )
    responses = tmp_path / "controls.jsonl"
    write_jsonl(responses, records)
    extraction = script("03_extract.py")
    provenance = dict(
        model="tiny-test-model",
        resolved_model_commit="a" * 40,
        resolved_tokenizer_commit="a" * 40,
        tokenizer="character-test",
        dtype="float32",
        hf_attention_implementation="eager",
    )
    monkeypatch.setattr(
        extraction,
        "load_hooked_model",
        lambda *a, **kw: SimpleNamespace(model=model, provenance=provenance),
    )
    out = tmp_path / "extracted"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "03_extract.py",
            "--responses",
            str(responses),
            "--model",
            "tiny-test-model",
            "--revision",
            "a" * 40,
            "--dtype",
            "float32",
            "--device",
            "cpu",
            "--layers",
            "0",
            "--max-tokens",
            "128",
            "--dataset-role",
            "calibration_only",
            "--out",
            str(out),
            "--runs-dir",
            str(tmp_path / "runs"),
        ],
    )
    assert extraction.main() == 0
    actual = list(read_shard(out, "activations"))
    assert len(actual) == 2 and all(np.isfinite(r["layer_0"]).all() for r in actual)
    assert json.loads((out / "exclusions.json").read_text()) == []
