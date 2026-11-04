"""Small deterministic contract tests for the exploratory length comparison."""
import importlib.util
import pathlib
import unittest

HERE = pathlib.Path(__file__).resolve().parent
SOURCE = HERE / 'analysis.py'
spec = importlib.util.spec_from_file_location('liars_length_analysis', SOURCE)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def row(uid, label, length, score):
    scores = {seed: {model: score for model in mod.MODELS} for seed in mod.SEEDS}
    return {'response_id': uid, 'label': label, 'excluded': False, 'group': uid,
            'n_tokens': length + 3, 'response_start': 3, 'scores': scores}


class TestLengthSensitivity(unittest.TestCase):
    def test_equal_length_rank_and_coverage(self):
        rows = [row('p1', 1, 5, 8), row('p2', 1, 9, 1),
                row('n1', 0, 5, 4), row('n2', 0, 9, 2), row('n3', 0, 9, 1)]
        result = mod.analyze(rows)
        self.assertEqual(result['sample']['scored'], 5)
        self.assertEqual(result['token_count_matched_seed42']['0']['pairs'], 3)
        self.assertEqual(result['token_count_matched_seed42']['0']['positive_coverage'], 2)
        self.assertAlmostEqual(result['token_count_matched_seed42']['0']['auc']['probe'], 0.5)

    def test_bad_labels_and_duplicate_ids_fail(self):
        rows = [row('p', 1, 5, 2), row('n', 0, 5, 1)]
        with self.assertRaises(ValueError):
            mod.analyze([rows[0], rows[0]])
        rows[0]['label'] = 2
        with self.assertRaises(ValueError):
            mod.analyze(rows)

    def test_original_polarity_and_ties(self):
        self.assertEqual(mod.compare(1, 2), 0)
        self.assertEqual(mod.compare(2, 1), 1)
        self.assertEqual(mod.compare(1, 1), 0.5)

    def test_official_mismatch_fails(self):
        rows = [row('p', 1, 5, 2), row('n', 0, 5, 1)]
        official = {'primary': {'auroc': {seed: {model: 0 for model in mod.MODELS}
                                          for seed in mod.SEEDS}}}
        with self.assertRaisesRegex(ValueError, 'archived AUROC mismatch'):
            mod.analyze(rows, official)


if __name__ == '__main__':
    unittest.main()
