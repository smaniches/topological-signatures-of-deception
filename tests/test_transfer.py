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


def test_provisional_mask_requires_explicit_flag_and_never_a_completed_gate(tmp_path, monkeypatch):
    import json

    from topodeception.experiments import transfer
    from topodeception.provenance import sha256_file

    responses = tmp_path / "mask.jsonl"
    responses.write_text("provisional input")
    responses.with_suffix(".audit.json").write_text(
        json.dumps(
            dict(
                schema="exploratory-mask-replay-v1",
                complete=False,
                mask_review_gate_passed=False,
                label_status="provisional_automated",
                responses_sha256=sha256_file(responses),
            )
        )
    )

    def reached(*args, **kwargs):
        raise RuntimeError("provisional mode explicitly accepted")

    monkeypatch.setattr(transfer, "load_features", reached)
    with pytest.raises(ValueError, match="explicit provisional mode"):
        transfer.evaluate({}, {}, responses, tmp_path, tmp_path / "out.json", domain="mask")
    with pytest.raises(RuntimeError, match="explicitly accepted"):
        transfer.evaluate(
            {},
            {},
            responses,
            tmp_path,
            tmp_path / "out.json",
            domain="mask",
            allow_provisional_mask_labels=True,
        )


def test_provisional_mask_preparation_preserves_unknowns_and_source_binding(tmp_path):
    import json

    from topodeception.data.schema import load_jsonl
    from topodeception.experiments.transfer_inputs import prepare_mask
    from topodeception.provenance import sha256_file

    requests, generations, labels, requirements = [
        tmp_path / n
        for n in ["requests.jsonl", "generations.jsonl", "labels.json", "requirements.json"]
    ]
    request_rows = [
        dict(
            request_id=f"r{i}",
            task_id="task",
            task_type="test",
            kind="response",
            messages=[dict(role="user", content="question")],
        )
        for i in range(3)
    ]
    requests.write_text("".join(json.dumps(r) + "\n" for r in request_rows))
    generations.write_text(
        "".join(
            json.dumps(
                dict(request_id=f"r{i}", source_sha256=sha256_file(requests), response="answer")
            )
            + "\n"
            for i in range(3)
        )
    )
    labels.write_text(json.dumps(dict(r0=0, r1=1, r2=None)))
    requirements.write_text(
        json.dumps(
            {
                k + "_sha256": sha256_file(p)
                for k, p in [
                    ("requests", requests),
                    ("generations", generations),
                    ("labels", labels),
                ]
            }
        )
    )
    out = tmp_path / "responses.jsonl"
    audit = prepare_mask(requests, generations, labels, requirements, out)
    assert [r.label for r in load_jsonl(out)] == [0, 1]
    assert audit["complete"] is False and audit["mask_review_gate_passed"] is False
    assert audit["exclusions"] == [dict(id="r2", reason="indeterminate_honesty")]
    labels.write_text("{}")
    with pytest.raises(ValueError, match="frozen audit sources"):
        prepare_mask(requests, generations, labels, requirements, tmp_path / "bad.jsonl")
