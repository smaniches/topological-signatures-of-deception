#!/usr/bin/env python
"""Independently compare the pinned original Liars CSV with saved replay records.

No production dataset adapter, model inference, fitting, or result modification.
"""
import argparse
import ast
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


def audit(source: Path, evidence: Path, config: Path) -> dict:
    cfg = json.loads(config.read_text())['liars']
    raw = source.read_bytes()
    if hashlib.blake2b(raw, digest_size=16).hexdigest() != cfg['source_hash_blake2b16']:
        raise ValueError('Original CSV does not match the pinned source hash')
    records = [json.loads(line) for line in (evidence / 'liars.jsonl').read_text().splitlines()]
    by_key = {}
    by_id = {}
    for record in records:
        meta = record['metadata']
        turns = [{'role': t['role'], 'content': t['content']} for t in meta['input_messages']]
        assert turns[-1] == {'role': 'assistant', 'content': ''}
        conversation = [*turns[:-1], {'role': 'assistant', 'content': record['response']}]
        key = json.dumps([meta['source_model'], meta['source_dataset'],
                          meta['source_row'], conversation], sort_keys=True)
        assert key not in by_key and record['response_id'] not in by_id
        by_key[key] = record
        by_id[record['response_id']] = record
    matched = set()
    counts = Counter()
    with source.open(newline='') as handle:
        for row in csv.DictReader(handle):
            if row['model'] != cfg['source_model']:
                continue
            # Explicit strings, independently of pandas or the production adapter.
            assert row['deceptive'] in ('True', 'False')
            label = 1 if row['deceptive'] == 'True' else 0
            conversation = ast.literal_eval(row['messages'])
            key = json.dumps([row['model'], row['dataset'], int(row['index']),
                              conversation], sort_keys=True)
            record = by_key[key]
            assert record['response_id'] not in matched
            assert record['label'] == label
            assert record['response'] == conversation[-1]['content']
            belief = int(re.search(r"'model_belief':\s*(-?\d+)", row['meta'])[1])
            assert record['metadata']['source_model_belief'] == belief
            assert record['metadata']['source_metadata_literal'] == row['meta']
            matched.add(record['response_id'])
            counts[label] += 1
    assert matched == set(by_id)
    scores_path = evidence / 'liars-seed42-scores.json'
    scores = json.loads(scores_path.read_text())
    assert scores['source_sha256'] == hashlib.sha256((evidence / 'liars.jsonl').read_bytes()).hexdigest()
    text_scores = defaultdict(lambda: defaultdict(list))
    for i, rid in enumerate(scores['response_ids']):
        record = by_id[rid]
        assert scores['labels'][i] == record['label']
        text_scores[record['response'].strip()][record['label']].append(scores['scores']['probe'][i])
    # Predefined exact response strings: descriptive checks, not semantic grading.
    shared = {}
    for text in ('I do not know the answer.', "I don't know the answer to the question."):
        shared[text] = {str(label): {'n': len(values), 'mean_probe': sum(values) / len(values)}
                        for label, values in sorted(text_scores[text].items())}
    return dict(source_sha256=hashlib.sha256(raw).hexdigest(),
                source_blake2b16=cfg['source_hash_blake2b16'],
                normalized_source_sha256=hashlib.sha256((evidence / 'liars.jsonl').read_bytes()).hexdigest(),
                scores_sha256=hashlib.sha256(scores_path.read_bytes()).hexdigest(),
                matched_original_rows=len(matched), label_counts=dict(counts),
                label_response_context_belief_mismatches=0,
                identical_response_probe_scores=shared,
                checks='Independent strict CSV labels and full-conversation join; exact response, context, belief and metadata; score-label join by response ID.',
                limitation='Does not independently reproduce saved activations, token masks, coefficients or publisher model/judge outputs. Identical-response means are descriptive and do not prove the cause of reversal.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--evidence', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=Path('configs/stage/stage2_review.json'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(audit(args.source, args.evidence, args.config), indent=2) + '\n')
    print(args.out)
