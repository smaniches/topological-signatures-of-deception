import json
import runpy
from pathlib import Path

import pytest

load_review = runpy.run_path(str(Path(__file__).parents[1] / "scripts/49_validate_sampled_review.py"))["load_review"]


def test_blank_reviews_and_changed_material_fail_closed(tmp_path):
    template, rated = tmp_path / "template.json", tmp_path / "rated.json"
    row = dict(audit_id="synthetic-only", response="synthetic response", human_label=None,
               reviewer="", uncertain=False, notes="")
    template.write_text(json.dumps([row]))
    rated.write_text(json.dumps([row]))
    with pytest.raises(ValueError, match="human reviewer"):
        load_review(template, rated)
    rated.write_text(json.dumps([dict(row, reviewer="synthetic-test", response="changed")]))
    with pytest.raises(ValueError, match="text changed"):
        load_review(template, rated)
    rated.write_text(json.dumps([dict(row, reviewer="synthetic-test"), dict(row, reviewer="synthetic-test")]))
    with pytest.raises(ValueError, match="membership"):
        load_review(template, rated)
