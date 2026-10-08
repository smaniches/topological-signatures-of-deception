"""Compare every decoded field, including true record identities and shard hashes."""

import argparse
from itertools import zip_longest

import numpy as np

from topodeception.extraction.store import read_shard
from topodeception.provenance import atomic_write_json

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument('reference')
ap.add_argument('new')
ap.add_argument('--expected-count', type=int, required=True)
ap.add_argument('--output', required=True)
ap.add_argument('--atol', type=float, default=0)
ap.add_argument('--report-only', action='store_true', help='measure numeric differences without accepting them as equivalent')
args = ap.parse_args()
report = {}
for name in ('trackA', 'activations'):
    fields = {}
    count = 0
    for old, new in zip_longest(read_shard(args.reference, name), read_shard(args.new, name)):
        assert old is not None and new is not None, 'record count mismatch'
        assert old.keys() == new.keys(), 'field set mismatch'
        assert old['record_id'] == new['record_id'], 'record identity/order mismatch'
        count += 1
        for field in old.keys() - {'record_id'}:
            left, right = old[field], new[field]
            assert left.shape == right.shape and left.dtype == right.dtype
            entry = fields.setdefault(field, dict(exact_records=0, max_abs_difference=0.0))
            entry['exact_records'] += int(np.array_equal(left, right))
            entry['max_abs_difference'] = max(
                entry['max_abs_difference'], float(np.max(np.abs(left - right)))
            )
            if not args.report_only or field == 'meta':
                np.testing.assert_allclose(left, right, rtol=0, atol=args.atol)
    assert count == args.expected_count, (count, args.expected_count)
    report[name] = dict(records=count, fields=fields)
atomic_write_json(args.output, report)
print(report)
