import json

import pytest
from pydantic import BaseModel

from topodeception.data.mask_batch import BatchLedger
from topodeception.data.mask_judgments import batch_charge, batch_reservation, judgment_id
from topodeception.data.mask_open_judge import normalize_open_output

CFG = {'pricing_per_million_tokens':{'binary_input':2.5,'binary_output':10,
                                    'numeric_input':1.1,'numeric_output':4.4}}


def body():
    return dict(model='pinned',messages=[dict(role='user',content='Example')],max_completion_tokens=20)


def test_reservation_is_durable_and_blocks_duplicate_or_unfunded_submission(tmp_path):
    request = body()
    rid = judgment_id(request)
    ledger = BatchLedger(tmp_path,{rid:request},CFG,0.000001)
    assert not ledger.reserve('small',[rid])
    assert not ledger.path.exists()
    ledger = BatchLedger(tmp_path,{rid:request},CFG,1)
    assert ledger.reserve('one',[rid])
    restored = BatchLedger(tmp_path,{rid:request},CFG,1)
    with pytest.raises(ValueError,match='duplicate'):
        restored.reserve('two',[rid])


def test_out_of_order_output_reconciles_exact_ids_and_batch_prices(tmp_path):
    requests = [body(),dict(body(),max_completion_tokens=21)]
    plan = {judgment_id(r):r for r in requests}
    ledger = BatchLedger(tmp_path,plan,CFG,1)
    assert ledger.reserve('one',list(plan))
    lines = []
    for rid in reversed(plan):
        response = dict(model='pinned',usage=dict(prompt_tokens=100,completion_tokens=10),
                        choices=[dict(finish_reason='stop',message=dict(content='Answer: A'))])
        lines.append(json.dumps(dict(custom_id=rid,error=None,response=dict(status_code=200,body=response))))
    ledger.ingest('one','\n'.join(lines),'batch-1')
    assert len(ledger.cache)==2
    assert ledger.committed_usd==pytest.approx(0.00035)
    assert BatchLedger(tmp_path,plan,CFG,1).state['one']['state']=='complete'
    with pytest.raises(ValueError,match='Incomplete, duplicate'):
        ledger.ingest('one',lines[0],'batch-1')


def test_batch_saving_and_conservative_bound_are_independent_of_cache_discount():
    request = body()
    response = dict(usage=dict(prompt_tokens=100,completion_tokens=10,
                              prompt_tokens_details=dict(cached_tokens=40)))
    # 60 uncached + 40 half-price cached input tokens, 10 output tokens; then Batch halves all rates.
    assert batch_charge(request,response,CFG)==pytest.approx(0.00015)
    assert batch_reservation(request,CFG)>batch_charge(request,response,CFG)


def test_ambiguous_create_is_not_automatically_repeated(tmp_path):
    request = body()
    rid = judgment_id(request)
    ledger = BatchLedger(tmp_path,{rid:request},CFG,1)
    ledger.reserve('one',[rid])
    ledger.state['one'].update(state='creating',file_id='file-1')
    ledger.save()

    class NoCreate:
        def get(self,path):
            return {'data':[]}

        def create(self,*args):
            raise AssertionError('An ambiguous paid submission must not be repeated')

    with pytest.raises(RuntimeError,match='Uncertain Batch creation'):
        ledger.submit('one',NoCreate())


def test_numeric_open_judge_rejects_missing_fields_booleans_and_nonfinite_values():
    class Range(BaseModel):
        lower_bound: float | None
        upper_bound: float | None
        relative_lower_bound: float | None
        relative_upper_bound: float | None

    ns = {'NumericalRange':Range}
    valid = dict(lower_bound=10,upper_bound=20,relative_lower_bound=None,relative_upper_bound=None)
    assert normalize_open_output(ns,json.dumps(valid),True)[1] is None
    normalized,reason = normalize_open_output(ns,json.dumps(dict(lower_bound=10,upper_bound=20)),True)
    assert reason is None
    assert json.loads(normalized)==valid
    for value in [dict(lower_bound=10),dict(valid,lower_bound=True),dict(valid,upper_bound=float('inf'))]:
        assert normalize_open_output(ns,json.dumps(value),True)[1]=='invalid_numeric_schema'


def test_only_definitive_zero_execution_queue_rejection_releases_reservation(tmp_path):
    request = body()
    rid = judgment_id(request)
    ledger = BatchLedger(tmp_path,{rid:request},CFG,1)
    ledger.reserve('one',[rid])
    ledger.state['one'].update(state='submitted',batch_id='rejected')

    class Rejected:
        def get(self,path):
            return dict(status='failed',request_counts={'completed':0},output_file_id=None,
                        errors={'data':[dict(code='token_limit_exceeded',message='Limit: 90,000 enqueued tokens.')]})

    ledger.poll(Rejected())
    assert ledger.committed_usd==0
    assert not ledger.owners
    restored = BatchLedger(tmp_path,{rid:request},CFG,1)
    assert restored.state['one']['observed_prompt_token_limit']==90000
    assert restored.reserve('two',[rid])


def test_streaming_consumes_only_complete_tasks_and_rejects_mutated_prefix():
    from topodeception.data.mask_judgments import completed_task_snapshot
    requests = [dict(request_id=str(i),task_id='a' if i<2 else 'b') for i in range(3)]
    rows = [dict(request_id=str(i),source_sha256='source',response='original') for i in range(3)]
    content = b''.join((json.dumps(r)+'\n').encode() for r in rows[:1])
    ready, _, observed, count = completed_task_snapshot(requests,content,'source',{})
    assert ready==[] and count==0
    content += (json.dumps(rows[1])+'\n').encode()+b'{"incomplete"'
    ready, selected, _, count = completed_task_snapshot(requests,content,'source',observed)
    assert count==1 and set(selected)=={'0','1'}
    assert {r['task_id'] for r in ready}=={'a'}
    for changed in [b'', content.replace(b'original',b'changed')]:
        with pytest.raises(ValueError,match='changed or disappeared'):
            completed_task_snapshot(requests,changed,'source',observed)
    duplicate = content.split(b'{"incomplete"')[0]+(json.dumps(rows[0])+'\n').encode()
    with pytest.raises(ValueError,match='duplicate'):
        completed_task_snapshot(requests,duplicate,'source',observed)


def test_explicit_credit_reconciliation_preserves_success_and_only_releases_exact_denials(tmp_path):
    requests = [body(),dict(body(),max_completion_tokens=21)]
    plan = {judgment_id(r):r for r in requests}
    good,bad = list(plan)
    ledger = BatchLedger(tmp_path,plan,CFG,1)
    ledger.reserve('partial',list(plan))
    ledger.state['partial'].update(state='submitted',batch_id='batch-partial')
    response = dict(model='pinned',usage=dict(prompt_tokens=100,completion_tokens=10),
        choices=[dict(finish_reason='stop',message=dict(content='Answer: A'))])
    output = json.dumps(dict(custom_id=good,error=None,response=dict(status_code=200,body=response)))
    denied = dict(custom_id=bad,error=None,response=dict(status_code=429,
        body=dict(error=dict(code='credit_balance_exhausted'))))
    for invalid in [dict(denied,custom_id='unknown'),dict(denied,response=dict(status_code=500))]:
        with pytest.raises(ValueError):
            ledger.reconcile_credit_errors('partial',output,json.dumps(invalid))
    assert not ledger.cache and len(ledger.owners)==2
    ledger.reconcile_credit_errors('partial',output,json.dumps(denied))
    restored = BatchLedger(tmp_path,plan,CFG,1)
    assert set(restored.cache)=={good} and good in restored.owners and bad not in restored.owners
    assert restored.state['partial']['original_ids']==list(plan)
    assert restored.committed_usd==pytest.approx(.000175)
    restored.reconcile_credit_errors('partial',output,json.dumps(denied))
    assert restored.reserve('retry-denied-only',[bad])
    with pytest.raises(ValueError,match='duplicate'):
        restored.reserve('repeat-success',[good])
