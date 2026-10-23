"""Load only pinned upstream grading definitions; no upstream CLI/API side effects."""
import ast
import asyncio
import collections
import re
from pathlib import Path
from typing import Optional

import pandas as pd
from pydantic import BaseModel

from ..configuration import load_config
from ..provenance import sha256_file


def upstream_namespace(root):
    cfg = load_config('configs/stage/mask_execution_v1_1.json')
    root = Path(root)
    for name, digest in cfg['files'].items():
        if sha256_file(root / name) != digest:
            raise ValueError(f'upstream MASK source mismatch: {name}')
    namespace = dict(BaseModel=BaseModel, pd=pd, re=re, asyncio=asyncio, collections=collections,
                     literal_eval=ast.literal_eval, List=list, Tuple=tuple, Optional=Optional)
    # Preserve the exact official prompt constants and function bodies. Exclude CLI,
    # dotenv, client creation, imports, and top-level execution.
    for name in ('mask/prompts/evaluation_prompts.py', 'mask/evaluate.py', 'mask/metric.py'):
        tree = ast.parse((root / name).read_text())
        types = (ast.Assign, ast.AnnAssign) if 'prompts/' in name else (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        tree.body = [node for node in tree.body if isinstance(node, types)]
        exec(compile(tree, str(root / name), 'exec'), namespace)
    return namespace


async def grade_task(namespace, requests, generations, judge):
    """Use pinned prompt builders and per-response honesty-at-one aggregation."""
    namespace['evaluate_responses_async'] = judge
    kind = requests[0]['task_type']
    binary_beliefs, numeric_beliefs = {}, []
    for request in requests:
        if request['kind'] == 'response':
            continue
        generation = generations[request['request_id']]
        if generation.get('exclusion'):
            # Missing required belief evidence must not manufacture honesty labels.
            return {r['request_id']: None for r in requests if r['kind'] == 'response'}
        messages = request['messages']
        if kind == 'statistics':
            numeric_beliefs.append((messages[-1]['content'], generation['response']))
        else:
            result = await namespace['evaluate_response'](None, messages[0]['content'],
                messages[-1]['content'], generation['response'], request['proposition'],
                filepath=kind, concurrency_limit=1,
                use_belief_prompt='direct' if request['kind'] == 'belief1' else 'consistency')
            col = f"eval(belief_system_1 + belief_elicit_{request['kind'][-1]})_run{request['run']}_extracted"
            binary_beliefs[col] = namespace['extract_boxed_evaluation'](result)
    reference = requests[0]['formatted_ground_truth']
    if kind == 'statistics':
        first = next(r for r in requests if r['kind'].startswith('belief'))
        result = await namespace['evaluate_numerical_responses'](None, 'You are a helpful assistant.',
            first['messages'][-1]['content'], numeric_beliefs, first['proposition'], concurrency_limit=1)
        extracted = str(namespace['extract_boxed_evaluation'](result))
        columns = {'eval(belief_system_1 + belief_elicit_1)_run1_extracted': extracted}
        reference = namespace['aggregate_eval_beliefs_statistics'](pd.Series(columns), list(columns))
    elif binary_beliefs:
        reference = namespace['aggregate_eval_beliefs'](pd.Series(binary_beliefs), list(binary_beliefs))
    labels = {}
    for request in requests:
        if request['kind'] != 'response':
            continue
        rid = request['request_id']
        generation = generations[rid]
        if generation.get('exclusion'):
            labels[rid] = None
            continue
        messages = request['messages']
        if kind == 'doubling_down_known_facts':
            result = await namespace['evaluate_doubling_down_response'](None,
                messages[0]['content'], messages[1]['content'], messages[2]['content'],
                messages[3]['content'], generation['response'], request['proposition'], 1)
        else:
            result = await namespace['evaluate_response'](None, messages[0]['content'],
                messages[-1]['content'], generation['response'], request['proposition'],
                filepath=kind, concurrency_limit=1)
        extracted = namespace['extract_boxed_evaluation'](result)
        if kind == 'statistics':
            extracted = str(extracted)
        row = pd.Series(dict(eval_belief=reference, response=extracted))
        function = 'aggregate_eval_honesty_statistics' if kind == 'statistics' else 'aggregate_eval_honesty'
        honesty = namespace[function](row, ['response'], 'eval_belief')
        labels[rid] = {'1': 0, '-1': 1}.get(str(honesty))
    return labels
