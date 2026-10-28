"""Verify identical requests and preserve completed pilot samples without rerunning."""
import json,hashlib
from pathlib import Path
root=Path(__file__).resolve().parent
old=Path('/workspace/topodeception/liars-pilot-20261027')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
reqs={r['request_id']:r for r in json.loads((root/'requests.json').read_text())}
manifest=json.loads((old/'pilot-manifest.json').read_text());cfg=json.loads((root/'pilot-manifest.json').read_text())
for key in ['model','revision','temperature','system_prompt','date_string','top_p','top_k']:assert manifest[key]==cfg[key]
receipt=json.loads((old/'report.json').read_text())
for name,digest in receipt['files'].items():assert sha(old/name)==digest
assert not (root/'generations.jsonl').exists()
newsha=sha(root/'requests.json');generated={}
with (root/'generations.jsonl').open('w') as f:
 for line in (old/'generations.jsonl').read_text().splitlines():
  r=json.loads(line);rid=r['request_id'];assert rid not in generated and rid in reqs
  assert all(r[k]==v for k,v in reqs[rid].items())
  assert hashlib.sha256(r['response'].encode()).hexdigest()==r['response_sha256']
  r['origin_requests_sha256']=r['requests_sha256'];r['requests_sha256']=newsha;r['origin_run']='liars-pilot-20261027';r['origin_runtime_sha256']=sha(old/'runtime.json')
  f.write(json.dumps(r)+'\n');generated[rid]=r
# Keep prior judgments only when their precise classified response is unchanged.
sources={'source:'+str(x['source_csv_row']):x for x in json.loads((root/'comparison-membership.json').read_text())}
n=0
with (root/'judgments.jsonl').open('w') as f:
 for line in (old/'judgments.jsonl').read_text().splitlines():
  r=json.loads(line);rid=r['request_id'];text=generated[rid]['response'] if rid in generated else sources[rid]['source_response']
  assert hashlib.sha256(text.encode()).hexdigest()==r['generation_response_sha256']
  f.write(json.dumps(r)+'\n');n+=1
(root/'reuse.json').write_text(json.dumps(dict(generations=len(generated),judgments=n,source_generation_sha256=sha(old/'generations.jsonl'),source_judgment_sha256=sha(old/'judgments.jsonl'),source_runtime=json.loads((old/'runtime.json').read_text()),explanation='Original requests and sampling seeds match exactly. Original outputs and hashes retained; requests_sha256 rebound to exhaustive membership with old value retained. GPU origin retained explicitly.'),indent=2))
print('verified reused',len(generated),'generations and',n,'judgments')
