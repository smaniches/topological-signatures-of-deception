import json

from topodeception.provenance import RunManifest


def test_parallel_seed_manifests_do_not_overwrite(tmp_path):
    common = dict(stage="test", config={}, commit="abc123", env={},
                  started_at="2026-10-05T10:01:53.000000+00:00")
    first = RunManifest(seed=43, metrics={"seed":43}, **common).finish(tmp_path)
    second = RunManifest(seed=44, metrics={"seed":44}, **common).finish(tmp_path)
    assert first != second
    assert json.loads(first.read_text())["metrics"] == {"seed":43}
    assert json.loads(second.read_text())["metrics"] == {"seed":44}
