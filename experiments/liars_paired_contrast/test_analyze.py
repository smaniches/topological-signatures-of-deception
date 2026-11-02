import gzip
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from analyze import MODELS, SEEDS, load, matched_groups, per_group_scores, pooled_auc, report

def row(uid, grp, lab, probe, topo):
    base = dict(probe=probe, track_a=topo, probe_plus_topology=topo,
                controls_only=probe, probe_plus_controls=probe)
    assert set(base) == set(MODELS)
    return dict(response_id=uid, group=grp, label=lab, excluded=False,
                quality_flags=[], scores={s:base.copy() for s in SEEDS})

class TestAnalysis(unittest.TestCase):
    def setUp(self):
        self.rows = [row("p1","q1",1,0,2),row("n1","q1",0,1,1),
                     row("p2","q2",1,1,0),row("n2","q2",0,0,1),
                     row("z","q3",0,9,9)]

    def test_conditional_groups_and_complementarity(self):
        groups, eligible = matched_groups(self.rows)
        self.assertEqual(len(groups),3)
        self.assertEqual(len(eligible),2)
        out = per_group_scores(eligible, "42")
        self.assertEqual(out["q1"]["auc"]["probe"],0)
        self.assertEqual(out["q1"]["auc"]["track_a"],1)
        self.assertEqual(out["q2"]["auc"]["probe"],1)
        self.assertEqual(out["q2"]["auc"]["track_a"],0)
        self.assertEqual(sum(x["complementarity"]["topo_only_probe_wrong"] for x in out.values()),1)

    def test_report_reproducible(self):
        a=report(self.rows,"test",200,7)
        b=report(self.rows,"test",200,7)
        self.assertEqual(a,b)
        self.assertEqual(a["n_matched_pairs"],2)
        self.assertEqual(a["n_mixed_label_groups"],2)
        self.assertEqual(a["results"]["42"]["question_macro_auc"]["track_a"],0.5)
        self.assertAlmostEqual(pooled_auc(self.rows,"42","probe"),1.0/3.0)

    def test_frozen_byte_hash_protected(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)
            raw=("\n".join(json.dumps(r) for r in self.rows)+"\n").encode()
            (p/"scores.gz").write_bytes(gzip.compress(raw))
            (p/"complete.json").write_text(json.dumps({"complete":True,"rows":len(self.rows),
                  "scores_sha256":hashlib.sha256(raw).hexdigest()}))
            rows, sha=load(p/"scores.gz",p/"complete.json")
            self.assertEqual(rows,self.rows)
            self.assertEqual(sha,hashlib.sha256(raw).hexdigest())
            (p/"complete.json").write_text(json.dumps({"complete":True,"rows":len(self.rows),
                  "scores_sha256":"0"*64}))
            with self.assertRaises(ValueError):load(p/"scores.gz",p/"complete.json")

if __name__=="__main__":unittest.main()
