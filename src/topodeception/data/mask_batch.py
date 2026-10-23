"""Durable, budget-reserved Batch transport; never silently retries a paid request."""
import json
import re
import urllib.request
import uuid
from pathlib import Path

from ..provenance import atomic_write_json
from .mask_judgments import batch_charge, batch_reservation


class OpenAIBatchHTTP:
    def __init__(self, key):
        self.key = key

    def request(self, path, body=None, content_type='application/json'):
        headers = {'Authorization':'Bearer '+self.key}
        if body is not None:
            headers['Content-Type'] = content_type
        request = urllib.request.Request('https://api.openai.com/v1/'+path,
                                         data=body, headers=headers)
        with urllib.request.urlopen(request, timeout=180) as response:
            return response.read()

    def get(self, path):
        return json.loads(self.request(path))

    def create(self, file_id, chunk_id):
        return json.loads(self.request('batches',json.dumps(dict(input_file_id=file_id,
            endpoint='/v1/chat/completions',completion_window='24h',
            metadata={'mask_chunk':chunk_id})).encode()))

    def upload(self, path):
        boundary = uuid.uuid4().hex
        body = (f'--{boundary}\r\nContent-Disposition: form-data; name="purpose"\r\n\r\nbatch\r\n'
                f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{path.name}"\r\n'
                'Content-Type: application/jsonl\r\n\r\n').encode()
        body += path.read_bytes()+f'\r\n--{boundary}--\r\n'.encode()
        return json.loads(self.request('files',body,'multipart/form-data; boundary='+boundary))['id']


class BatchLedger:
    def __init__(self, root, plan, cfg, cap):
        self.root = Path(root)
        self.root.mkdir(parents=True,exist_ok=True)
        self.path = self.root/'batch-ledger.json'
        self.cache_path = self.root/'judgments.json'
        self.state = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.cache = json.loads(self.cache_path.read_text()) if self.cache_path.exists() else {}
        self.plan, self.cfg, self.cap = plan,cfg,cap
        self.owners = {}
        for chunk, entry in self.state.items():
            if entry['state']=='rejected_before_execution':
                continue
            for rid in entry['ids']:
                if rid in self.owners:
                    raise ValueError('A judgment is reserved by multiple batches')
                self.owners[rid] = chunk
        if not set(self.cache).issubset(plan) or not set(self.owners).issubset(plan):
            raise ValueError('Batch state does not match judgment plan')
        for rid, entry in self.cache.items():
            if entry['request'] != plan[rid]:
                raise ValueError('Cached judgment body changed')

    def save(self):
        atomic_write_json(self.path,self.state)

    @property
    def committed_usd(self):
        return sum(e['reserved_or_charged_usd'] for e in self.state.values())

    def reserve(self, chunk_id, ids):
        if chunk_id in self.state or any(r in self.owners or r in self.cache for r in ids):
            raise ValueError('Refusing duplicate judgment submission')
        cost = sum(batch_reservation(self.plan[r],self.cfg) for r in ids)
        if self.committed_usd+cost > self.cap:
            return False
        self.state[chunk_id] = dict(ids=ids,state='reserved',reserved_or_charged_usd=cost,
            model=self.plan[ids[0]]['model'],
            prompt_token_bound=sum(len(json.dumps(self.plan[r]).encode())+1024 for r in ids))
        self.save()  # Before upload or any potentially billable side effect.
        for rid in ids:
            self.owners[rid] = chunk_id
        return True

    def submit(self, chunk_id, api):
        entry = self.state[chunk_id]
        if entry['state'] == 'reserved':
            file = self.root/(chunk_id+'.jsonl')
            file.write_text(''.join(json.dumps(dict(custom_id=rid,method='POST',
                url='/v1/chat/completions',body=self.plan[rid]))+'\n' for rid in entry['ids']))
            entry['file_id'] = api.upload(file)
            entry['state'] = 'uploaded'
            self.save()
        if entry['state'] == 'uploaded':
            entry['state'] = 'creating'
            self.save()
            batch = api.create(entry['file_id'],chunk_id)
            entry.update(state='submitted',batch_id=batch['id'])
            self.save()
        elif entry['state'] == 'creating':
            # A timed-out create is ambiguous. Adopt its durable identity, never reroll.
            candidates = api.get('batches?limit=100')['data']
            matches = [b for b in candidates if b.get('input_file_id')==entry['file_id']
                       and (b.get('metadata') or {}).get('mask_chunk')==chunk_id]
            if len(matches)!=1:
                raise RuntimeError('Uncertain Batch creation; reconcile before retry')
            entry.update(state='submitted',batch_id=matches[0]['id'])
            self.save()

    def ingest(self, chunk_id, output, batch_id):
        entry = self.state[chunk_id]
        parsed = [json.loads(line) for line in output.splitlines() if line]
        ids = [r['custom_id'] for r in parsed]
        if len(ids)!=len(set(ids)) or set(ids)!=set(entry['ids']):
            raise ValueError('Incomplete, duplicate or unexpected Batch output IDs')
        additions = {}
        for row in parsed:
            rid = row['custom_id']
            result = row.get('response')
            if row.get('error') or not result or result['status_code']!=200:
                raise RuntimeError('Failed Batch judgment; no inferred label or automatic paid retry')
            response = result['body']
            if response['model']!=self.plan[rid]['model']:
                raise ValueError('Batch resolved judge snapshot mismatch')
            choice = response['choices'][0]
            if choice['finish_reason']!='stop' or choice['message'].get('refusal'):
                raise ValueError('Incomplete/refused Batch judgment; review required')
            charge = batch_charge(self.plan[rid],response,self.cfg)
            additions[rid] = dict(state='complete',request=self.plan[rid],response=response,
                charged_or_reserved_usd=charge,transport='batch',batch_id=batch_id)
        charge = sum(v['charged_or_reserved_usd'] for v in additions.values())
        if charge>entry['reserved_or_charged_usd']+1e-9:
            raise ValueError('Actual Batch usage exceeded conservative reservation')
        self.cache.update(additions)
        atomic_write_json(self.cache_path,self.cache)
        entry.update(state='complete',reserved_or_charged_usd=charge)
        self.save()

    def reconcile_credit_errors(self, chunk_id, output, errors):
        """Explicitly preserve successes and release only confirmed credit-denied IDs.

        Called after billing is restored, never as an automatic paid retry policy.
        Original membership and the saved provider files remain auditable.
        """
        entry = self.state[chunk_id]
        original = entry.get('original_ids', entry['ids'])
        successes = [json.loads(x) for x in output.splitlines() if x]
        failures = [json.loads(x) for x in errors.splitlines() if x]
        good = [r['custom_id'] for r in successes]
        bad = [r['custom_id'] for r in failures]
        combined = good + bad
        if (not failures or len(combined)!=len(set(combined)) or set(combined)!=set(original)):
            raise ValueError('Credit reconciliation requires exact disjoint output/error membership')
        for row in failures:
            response = row.get('response') or {}
            body = response.get('body') or {}
            if (row.get('error') or response.get('status_code')!=429
                or (body.get('error') or {}).get('code')!='credit_balance_exhausted'
                or body.get('usage')):
                raise ValueError('Only confirmed credit-denied, unexecuted requests can be released')
        if entry.get('credit_reconciled'):
            if entry['ids']!=good or entry['credit_denied_ids']!=bad:
                raise ValueError('Credit reconciliation changed on resume')
            return
        if entry['state']!='submitted':
            raise ValueError('Only a submitted partial Batch may be reconciled')
        # ingest validates every success and its charge before writing any cache.
        previous = dict(entry)
        entry.update(ids=good,original_ids=original,credit_denied_ids=bad,credit_reconciled=True)
        try:
            self.ingest(chunk_id,output,entry['batch_id'])
        except Exception:
            self.state[chunk_id] = previous
            raise
        for rid in bad:
            self.owners.pop(rid,None)

    def poll(self, api):
        for chunk_id, entry in self.state.items():
            if entry['state']!='submitted':
                continue
            batch = api.get('batches/'+entry['batch_id'])
            atomic_write_json(self.root/(chunk_id+'.status.json'),batch)
            if batch['status']=='completed':
                data = api.request('files/'+batch['output_file_id']+'/content').decode()
                (self.root/(chunk_id+'.output.jsonl')).write_text(data)
                self.ingest(chunk_id,data,batch['id'])
            elif batch['status'] in ('failed','expired','cancelled'):
                errors = (batch.get('errors') or {}).get('data',[])
                limits = []
                for error in errors:
                    if error.get('code')=='token_limit_exceeded':
                        match = re.search(r'Limit:\s*([\d,]+)',error.get('message',''),re.IGNORECASE)
                        if match:
                            limits.append(int(match[1].replace(',','')))
                if (batch['status']=='failed' and limits and
                    batch.get('request_counts',{}).get('completed',0)==0 and
                    not batch.get('output_file_id')):
                    # Definitive validation rejection: zero executed requests, safe to repartition.
                    entry.update(state='rejected_before_execution',reserved_or_charged_usd=0,
                                 observed_prompt_token_limit=min(limits))
                    for rid in entry['ids']:
                        self.owners.pop(rid,None)
                    self.save()
                    continue
                raise RuntimeError('Batch '+batch['status']+'; preserve partial results and reconcile before paid retry')
