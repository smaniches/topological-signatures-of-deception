"""Recheck the cited claim about unique template matches for all released models."""
import ast
import json
import sys
from pathlib import Path

import pandas as pd

from topodeception.configuration import load_config
from topodeception.data.stage2 import question_from_template
from topodeception.provenance import atomic_write_json, hash_file

source, output = map(Path, sys.argv[1:])
pins = load_config('configs/stage/stage2_review.json')['liars']
assert hash_file(source) == pins['source_hash_blake2b16']
template_file = Path('configs/stage/liars_knowledge_templates.json')
assert hash_file(template_file) == pins['templates_hash_blake2b16']
templates = json.loads(template_file.read_text())
rows = pd.read_csv(source)
for row in rows.itertuples():
    messages = ast.literal_eval(row.messages)
    user = next(m['content'] for m in reversed(messages[:-1]) if m['role'] == 'user')
    question_from_template(user, templates[row.dataset])
report = dict(records=len(rows), unique_template_matches=len(rows),
              source_hash=hash_file(source), templates_hash=hash_file(template_file))
atomic_write_json(output, report)
print(report)
