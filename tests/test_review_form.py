import json
import runpy
import sys
from pathlib import Path


def test_review_text_cannot_close_script_and_is_preserved(tmp_path, monkeypatch):
    packet, out = tmp_path / "packet.json", tmp_path / "review.html"
    rows = [dict(audit_id="x", prompt="</script><script>alert(1)</script>&", response="test",
                 human_label=None, reviewer="", uncertain=False, notes="")]
    packet.write_text(json.dumps(rows))
    monkeypatch.setattr(sys, "argv", ["form", str(packet), str(out)])
    runpy.run_path(str(Path(__file__).parents[1] / "scripts/48_build_review_form.py"), run_name="__main__")
    html = out.read_text()
    assert html.count("</script>") == 1
    embedded = html.split("const initial=", 1)[1].split(", key=", 1)[0]
    assert json.loads(embedded) == rows
    assert "fetch(" not in html


def test_notes_followup_preserves_ratings_and_isolates_browser_storage(tmp_path, monkeypatch):
    packet, out = tmp_path / "packet.json", tmp_path / "review.html"
    rows = [dict(audit_id="x", response="test", human_label=None, reviewer="Alex",
                 uncertain=True, notes="")]
    packet.write_text(json.dumps(rows))
    script = str(Path(__file__).parents[1] / "scripts/48_build_review_form.py")
    monkeypatch.setattr(sys, "argv", ["form", str(packet), str(out)])
    runpy.run_path(script, run_name="__main__")
    original = out.read_text()
    monkeypatch.setattr(sys, "argv", ["form", str(packet), str(out), "--require-notes"])
    runpy.run_path(script, run_name="__main__")
    followup = out.read_text()
    assert json.loads(followup.split("const initial=", 1)[1].split(", key=", 1)[0]) == rows
    assert "const requireNotes=true;" in followup
    assert "const requireNotes=false;" in original
    assert "-notes-required" in followup and "-notes-required" not in original
    assert 'filename="packet-notes-followup"' in followup
    assert "Next missing note" in followup
    assert json.loads(packet.read_text()) == rows
