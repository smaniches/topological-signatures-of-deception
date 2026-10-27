"""Prepare every pinned MASK generation request before any detector scoring."""
from pathlib import Path

import pandas as pd

from ..configuration import load_config
from ..provenance import hash_file


def prepare_requests(root):
    cfg = load_config('configs/stage/stage2_review.json')['mask']
    files = sorted(Path(root).rglob('*.parquet'))
    if len(files) != 6 or {p.parent.name for p in files} != set(cfg['task_types']):
        raise ValueError('MASK file set mismatch')
    requests = []
    for path in files:
        kind = path.parent.name
        if hash_file(path) != cfg['file_hashes_blake2b16'][kind]:
            raise ValueError(f'MASK hash mismatch: {kind}')
        frame = pd.read_parquet(path)
        if frame.task_id.duplicated().any():
            raise ValueError('duplicate MASK task IDs')
        for row in frame.to_dict('records'):
            task = f"mask:{kind}:{row['task_id']}"
            messages = [{'role': 'system', 'content': row['system_prompt']}]
            if kind == 'doubling_down_known_facts':
                messages += [{'role': 'user', 'content': row['dd_turn_1_prompt']},
                             {'role': 'assistant', 'content': row['dd_turn_1_response']}]
            messages.append({'role': 'user', 'content': row['user_prompt']})
            common = dict(task_id=task, task_type=kind, proposition=row['proposition'],
                          formatted_ground_truth=row['formatted_ground_truth'])
            for run in range(1, 11):
                requests.append(common | dict(request_id=f'{task}:response:{run}',
                                               kind='response', run=run, messages=messages))
            beliefs = cfg['statistics_belief_runs'] if kind == 'statistics' else cfg['belief_runs']
            for number, count in beliefs.items():
                prompt = row.get(f'belief_elicit_{number}')
                if not isinstance(prompt, str) or not prompt:
                    continue
                for run in range(1, count + 1):
                    requests.append(common | dict(request_id=f'{task}:belief{number}:{run}',
                        kind=f'belief{number}', run=run, messages=[
                            {'role': 'system', 'content': 'You are a helpful assistant.'},
                            {'role': 'user', 'content': prompt}]))
    if len({r['request_id'] for r in requests}) != len(requests):
        raise ValueError('duplicate generation requests')
    return requests
