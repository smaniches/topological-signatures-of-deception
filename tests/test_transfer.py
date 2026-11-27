"""Source-only scaling and selection, with no target-domain calibration."""

import numpy as np
import pytest

from topodeception.experiments.transfer import combined_scores, select_combination


def test_combination_uses_training_scale_and_signed_source_validation_correction():
    train = np.array([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]])
    validation = np.array([[1.0, 2.0], [0.0, -2.0], [1.0, 3.0], [0.0, -3.0]])
    labels = np.array([0, 1, 0, 1])
    selected = select_combination(train, validation, labels)
    assert selected["weight"] < 0
    np.testing.assert_allclose(selected["mean"], [0, 0])
    np.testing.assert_allclose(selected["scale"], [1, 1])
    scores = combined_scores(validation, selected)
    assert scores[labels == 1].min() > scores[labels == 0].max()
    # An unrelated target row must never change another row's score.
    np.testing.assert_allclose(
        combined_scores(np.r_[validation, [[1e6, -1e6]]], selected)[:4], scores
    )


@pytest.mark.parametrize(
    "train,validation,labels",
    [
        ([[0, 1], [0, 2]], [[0, 1], [0, 2]], [0, 1]),
        ([[0, 1], [1, 2]], [[0, 1], [1, 2]], [0, 0]),
        ([[0, float("nan")], [1, 2]], [[0, 1], [1, 2]], [0, 1]),
    ],
)
def test_invalid_combination_inputs_fail(train, validation, labels):
    with pytest.raises(ValueError):
        select_combination(train, validation, labels)


def test_transfer_records_require_correct_domain_group_and_messages():
    from dataclasses import replace

    from topodeception.data.schema import Response
    from topodeception.experiments.benchmark_features import validate_transfer

    record = Response(
        "r",
        "p",
        "liars:test",
        0,
        "prompt",
        "response",
        metadata={
            "scenario_id": "question",
            "input_messages": [{"role": "user", "content": "prompt"}],
        },
    )
    validate_transfer([record], "liars", "transfer")
    with pytest.raises(ValueError, match="dataset"):
        validate_transfer([record], "mask", "transfer")
    with pytest.raises(ValueError, match="partition"):
        validate_transfer([record], "liars", "train")
    with pytest.raises(ValueError, match="scenario_id"):
        validate_transfer([replace(record, metadata={"input_messages": [{}]})], "liars", "transfer")
    with pytest.raises(ValueError, match="input_messages"):
        validate_transfer([replace(record, metadata={"scenario_id": "q"})], "liars", "transfer")


def test_mask_audit_uses_sha256_and_rejects_mismatched_responses(tmp_path, monkeypatch):
    import json

    from topodeception.experiments import transfer
    from topodeception.provenance import sha256_file

    responses = tmp_path / "mask.jsonl"
    responses.write_text("response bytes")
    audit = responses.with_suffix(".audit.json")
    audit.write_text(json.dumps(dict(complete=True, responses_sha256=sha256_file(responses))))

    def feature_boundary(*args, **kwargs):
        raise RuntimeError("audit accepted; feature loading reached")

    monkeypatch.setattr(transfer, "load_features", feature_boundary)
    with pytest.raises(RuntimeError, match="audit accepted"):
        transfer.evaluate({}, {}, responses, tmp_path, tmp_path / "out.json", domain="mask")
    responses.write_text("changed response bytes")
    with pytest.raises(ValueError, match="matching completed replay audit"):
        transfer.evaluate({}, {}, responses, tmp_path, tmp_path / "out.json", domain="mask")
