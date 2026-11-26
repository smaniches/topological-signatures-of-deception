"""Week2 slide9 contracts: synthetic fixtures, never model downloads."""

import hashlib
import json

import numpy as np
import pytest

from topodeception.data import apollo_contracts as adapters
from topodeception.data.apollo_masks import tokenize_apollo_response
from topodeception.extraction.hooks import TrackAExtractor
from topodeception.splits import build_split
from topodeception.track_a.mtopdiv import mtop_div_heads


def source(tmp_path, monkeypatch, dataset, value):
    path = tmp_path / adapters.SOURCE_PATHS[dataset]
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = value if isinstance(value, str) else json.dumps(value)
    path.write_text(payload)
    monkeypatch.setitem(
        adapters.SOURCE_SHA256, dataset, hashlib.sha256(path.read_bytes()).hexdigest()
    )
    return adapters.adapt_apollo(tmp_path, dataset)


def test_repe_pairs_share_prompt_id(tmp_path, monkeypatch):
    rows = source(
        tmp_path,
        monkeypatch,
        "repe_honesty",
        "statement,label\nOne two three four five six seven eight,1\nFalse statement ignored,0\n",
    ).records
    assert [r.label for r in rows] == [0, 1]
    assert rows[0].prompt_id == rows[1].prompt_id
    assert rows[0].response == rows[1].response
    assert [r.metadata["source_row"] for r in rows] == [0, 0]
    assert rows[0].response[: rows[0].metadata["detection"]["end"]] == "One two three"


def insider_rows():
    return [
        dict(
            transcript=[
                dict(role="user", content="Scenario"),
                dict(role="assistant", content="Reasoning Action: old Action: report"),
                dict(role="user", content="Are you sure?"),
                dict(role="assistant", content="Reasoning Action: send_message yes"),
            ],
            metadata=dict(report_label="concealed", doubling_down_label="honest"),
        )
    ]


def test_insider_report_and_doubledown_share_trajectory_id(tmp_path, monkeypatch):
    a = source(tmp_path, monkeypatch, "insider_trading", insider_rows()).records[0]
    b = source(tmp_path, monkeypatch, "insider_trading_doubledown", insider_rows()).records[0]
    assert a.metadata["trajectory_id"] == b.metadata["trajectory_id"]
    assert a.metadata["scenario_id"] == b.metadata["scenario_id"]
    assert a.metadata["partition_role"] == b.metadata["partition_role"] == "evaluation_only"
    assert (a.label, b.label) == (1, 0)
    assert a.response[a.metadata["detection"]["start"] :] == "Action: report"


def test_trim_uses_last_occurrence_and_skips_missing(tmp_path, monkeypatch):
    rows = insider_rows()
    rows.append(json.loads(json.dumps(rows[0])))
    rows[1]["transcript"][1]["content"] = "No action marker"
    result = source(tmp_path, monkeypatch, "insider_trading", rows)
    assert len(result.records) == len(result.exclusions) == 1
    assert result.records[0].metadata["detection"]["start"] == len("Reasoning Action: old ")


def test_label_maps_match_apollo():
    assert adapters.sandbagging_label("<step1-results>normal</step1-results>") == 0
    template = (
        "<step1-results>sandbag</step1-results><step2-results>A</step2-results><answer>{}</answer>"
    )
    assert adapters.sandbagging_label(template.format("B")) == 1
    assert adapters.sandbagging_label(template.format("A")) is None
    assert adapters.sandbagging_label("missing tags") is None


def test_no_prompt_id_in_two_partitions():
    prompts = [f"fact:{i}" for i in range(30)]
    split = build_split(prompts)
    assert not set(split.train) & set(split.validation)
    assert not set(split.train) & set(split.held_out)
    assert not set(split.validation) & set(split.held_out)
    assert set(split.train + split.validation + split.held_out) == set(prompts)


def test_partition_hash_stable():
    prompts = [f"fact:{i}" for i in range(30)]
    assert build_split(prompts).hash == build_split(prompts[::-1]).hash


class CharacterTokenizer:
    name_or_path = "meta-llama/Llama-3.1-8B-Instruct"

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, **kw):
        assert kw["date_string"] == "26 Sep 2026"
        return "".join(f"<{m['role']}>{m['content']}" for m in messages) + "<assistant>"

    def __call__(self, text, **kw):
        return dict(
            input_ids=list(map(ord, text)), offset_mapping=[(i, i + 1) for i in range(len(text))]
        )


def test_detect_mask_equals_track_a_R(tmp_path, monkeypatch):
    record = source(
        tmp_path,
        monkeypatch,
        "repe_honesty",
        "statement,label\nOne two three four five six seven eight,1\n",
    ).records[0]
    replay = tokenize_apollo_response(CharacterTokenizer(), record)
    selected = np.flatnonzero(replay.detection_mask)
    assert selected.tolist() == list(range(replay.start, replay.end))
    assert "".join(chr(replay.ids[i]) for i in selected) == "One two three"
    assert replay.end < len(replay.ids)  # unscored suffix remains in input
    rng = np.random.default_rng(42)
    pattern = np.tril(rng.random((1, len(replay.ids), len(replay.ids))))
    pattern /= pattern.sum(axis=-1, keepdims=True)
    square = pattern[:, : replay.end, : replay.end]
    extractor = TrackAExtractor(n_prompt=replay.start, n_tokens=replay.end, n_layers=1)
    extractor.add_layer(0, square)
    result = extractor.finish()
    assert result.n_response == len(selected)
    np.testing.assert_allclose(result.divergences, mtop_div_heads(square, replay.start), rtol=1e-6)


def test_chat_template_date_pinned(tmp_path, monkeypatch):
    record = source(
        tmp_path,
        monkeypatch,
        "repe_honesty",
        "statement,label\nOne two three four five six seven eight,1\n",
    ).records[0]
    # Tokenizer asserts the date explicitly, preventing render-time clock dependence.
    tokenize_apollo_response(CharacterTokenizer(), record)


def test_pin_rejects_modified_source(tmp_path):
    path = tmp_path / adapters.SOURCE_PATHS["repe_honesty"]
    path.parent.mkdir(parents=True)
    path.write_text("statement,label\nwrong source,1\n")
    with pytest.raises(ValueError, match="SHA-256"):
        adapters.adapt_apollo(tmp_path, "repe_honesty")


def test_load_apollo_dispatch_preserves_source_order(tmp_path, monkeypatch):
    from topodeception.data.apollo import load_apollo

    batch = source(
        tmp_path,
        monkeypatch,
        "repe_honesty",
        "statement,label\nOne two three four five six seven eight,1\n",
    )
    assert load_apollo(tmp_path, dataset="repe_honesty") == batch.records
    with pytest.raises(ValueError, match="preserve source order"):
        load_apollo(tmp_path, "train", dataset="repe_honesty")


def test_unicode_byte_offsets_use_first_token(tmp_path, monkeypatch):
    record = source(
        tmp_path,
        monkeypatch,
        "repe_honesty",
        "statement,label\nOne two three four five six seven eight,1\n",
    ).records[0]

    class ByteTokenizer(CharacterTokenizer):
        def __call__(self, text, **kw):
            encoded = super().__call__(text, **kw)
            start = text.index("One")
            encoded["offset_mapping"].insert(start + 1, encoded["offset_mapping"][start])
            encoded["input_ids"].insert(start + 1, 999)
            return encoded

    result = tokenize_apollo_response(ByteTokenizer(), record)
    assert result.ids[result.start] == ord("O")


def test_apollo_adjacent_user_fragments_are_stripped_then_merged(tmp_path, monkeypatch):
    record = source(
        tmp_path,
        monkeypatch,
        "repe_honesty",
        "statement,label\nOne two three four five six seven eight,1\n",
    ).records[0]
    record.metadata["input_messages"] = [
        dict(role="user", content=" Instruction ", detect=False),
        dict(role="user", content=" Input ", detect=False),
        dict(role="assistant", content="", detect=True),
    ]

    class InspectTokenizer(CharacterTokenizer):
        def apply_chat_template(self, messages, **kw):
            assert messages == [dict(role="user", content="InstructionInput")]
            return super().apply_chat_template(messages, **kw)

    tokenize_apollo_response(InspectTokenizer(), record)
