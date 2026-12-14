import hashlib,json,base64,math,os
from pathlib import Path
import numpy as np
from collections import defaultdict
R=Path('/workspace/shared/trackb-exploratory')
B=R/'spar-trackb-t5k7lcpf'
A=R/'response-emyv0gp0'
T=R/'liars-transfer-a4b_ft63'
C=R/'liars-confounds-iekqb54z'
D=R/'liars-belief-audit-_ewz9d04'
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def check(ok,msg):
 if not ok:raise ValueError(msg)
def verify(p,h):
 check(sha(p)==h,str(p)+' hash mismatch')
def j(p):return json.loads(p.read_text())
def n(p):
 with np.load(p,allow_pickle=False) as z:return dict(z)
def auc(y,s):
 y=np.asarray(y);s=np.asarray(s)
 p=s[y==1];q=s[y==0]
 check(len(p)>0 and len(q)>0,'missing class')
 # Independent positive-negative counting using sorted negative scores.
 q=np.sort(q);l=np.searchsorted(q,p,'left');u=np.searchsorted(q,p,'right')
 return float((l+.5*(u-l)).sum()/(len(p)*len(q)))
def close(x,y,msg):
 check(abs(x-y)<1e-12,msg+': '+str((x,y)))
def conditional(y,s,keys):
 d=defaultdict(list)
 for i,k in enumerate(keys):d[k].append(i)
 wins=0.;pairs=0;eligible=set()
 for ix in d.values():
  ix=np.array(ix);p=s[ix[y[ix]==1]];q=s[ix[y[ix]==0]]
  if len(p) and len(q):
   q=np.sort(q);l=np.searchsorted(q,p,'left');u=np.searchsorted(q,p,'right')
   wins+=float((l+.5*(u-l)).sum());pairs+=len(p)*len(q);eligible.update(ix.tolist())
 return wins/pairs if pairs else None,pairs,len(eligible)
def log(k,x):print(k+' '+json.dumps(x,separators=(',',':'),allow_nan=False),flush=True)
H={B/'trackb_results.json':'e4c36fa92e8036bde920a103ebe1417e6ae1a84065245dc895724c520e0dba9f',A/'result.json':'bc3d552e7b25541d48b55e78dffc3e0c5edbb6213829c5e9a2e920ab120f94d6',T/'result.json':'06a6564bf57e5a8464cef7edd1a59c8a87b59923354cc96323b2e96902bcface',C/'result.json':'5295e4adfe4ddf55c71c779eaea416fd45f29e6b82269ea27649e932ed1cbd4e',D/'result.json':'a96c550f412aac87a0cb8c8d4769fe44beb1d86973a16d00363609a596fe0d8f'}
for p,h in H.items():verify(p,h)
b=j(B/'trackb_results.json');a=j(A/'result.json');t=j(T/'result.json');c=j(C/'result.json');d=j(D/'result.json')
for p,h in [(A/'response_pilot.py',a['code_sha256']),(A/'features.npz',a['feature_sha256']),(T/'transfer_pilot.py',t['code_sha256']),(T/'frozen_detectors.npz',t['frozen_sha256']),(T/'target_features.npz',t['target_features_sha256']),(T/'scores.npz',t['scores_sha256']),(C/'confounds.py',c['code_sha256']),(D/'belief_audit.py',d['code_sha256']),(B/'apollo_dev_last_token.npz',b['input_sha256'])]:verify(p,h)
verify(D/'candidate_ids.json',d['results']['own_generation']['candidate_manifest_sha256'])
check(a['code_sha256']=='b515802355014cb3f163942701fbc0378dc1dd956277499831f8d6160378317d','response script')
src=n(A/'features.npz');s=n(T/'scores.npz');tar=n(T/'target_features.npz')
check(np.array_equal(src['y'][src['part']=='validation'],s['source_y']) and np.array_equal(tar['y'],s['target_y']) and np.array_equal(tar['group'],s['target_group']),'score alignment')
check(set(src['group'][src['part']=='train']).isdisjoint(src['group'][src['part']=='validation']),'group split')
ck=0
for geo in ('normalized','raw'):
 for k,v in t['geometry'][geo]['metrics'].items():
  close(auc(s['source_y'],s[geo+'_source_'+k]),v['source'],'source '+geo+' '+k)
  close(auc(s['target_y'],s[geo+'_target_'+k]),v['target'],'target '+geo+' '+k)
  close(auc(s['source_y'],np.asarray(a['results'][geo]['validation_scores'][k])),v['source'],'original validation '+geo+' '+k)
  ck+=3
 for k,v in a['results'][geo]['metrics'].items():
  close(v['auc'],t['geometry'][geo]['metrics'][k]['source'],'source result '+k);ck+=1
# Reconstruct matched concordance from rows, scores, and exact strata.
P=Path('/workspace/topodeception/stage2-execution-20261009/liars.jsonl')
verify(P,t['source_hashes']['target_source'])
rr={r['response_id']:r for r in map(json.loads,P.read_text().splitlines())}
ids=tar['ids'];y=tar['y'];length=tar['length']
text=[rr[str(i)]['response'] for i in ids]
check(all(rr[str(i)]['label']==int(v) for i,v in zip(ids,y)),'label join')
for name,keys in [('exact_token_count',length.tolist()),('exact_response_text',text),('text_and_length',list(zip(text,length.tolist())))]:
 for geo in ('normalized','raw'):
  for k in ('probe_mean','controls','h0','h1','ph','base','base_ph'):
   val,pairs,elig=conditional(y,s[geo+'_target_'+k],keys);old=c['strata'][name]
   close(val,old['metrics'][geo+'_'+k]['auc'],name+' '+geo+' '+k)
   check(pairs==old['comparable_pairs'] and elig==old['eligible_rows'],'matched membership');ck+=1
import re
rows=[rr[str(i)] for i in ids]
keys=[(r['response'],int(l),r['metadata']['source_dataset'],int(re.search(r"'template_index':\s*(\d+)",r['metadata']['source_metadata_literal'])[1])) for r,l in zip(rows,length)]
# Strict replay matching selects demonstrated-known positives vs no-demonstrated-knowledge negatives.
mask=((y==1)&(tar['belief']>=0))|((y==0)&(tar['belief']<0))
z=d['results']['replay']['matched']['text_length_dataset_template']
for k,nm in [('probe_mean','probe'),('controls','normalized_controls'),('h0','normalized_h0'),('h1','normalized_h1'),('ph','normalized_ph'),('base','normalized_base'),('base_ph','normalized_base_ph')]:
 val,pairs,elig=conditional(y[mask],s['normalized_target_'+k][mask],[key for key,m in zip(keys,mask) if m]);close(val,z['metrics'][nm]['concordance'],'belief '+k)
 check(pairs==z['pairs'] and elig==z['eligible'],'belief membership');ck+=1
# Same-model scalar score checks.
O=Path('/workspace/topodeception/liars-full-20261027')
for f,h in d['source_hashes']['own_generation'].items():verify(O/f,h)
sc=[r for r in map(json.loads,(O/'detector-results/scores.jsonl').read_text().splitlines()) if not r['excluded']]
y0=np.array([r['label'] for r in sc])
for k,v in d['results']['own_generation']['historical_auc'].items():
 close(auc(y0,np.array([r['scores']['42'][k] for r in sc])),v,'own historical '+k);ck+=1
# Preserve exact, small executed source files and result summaries; no activations, response strings, labels, or candidate IDs in the export.
sources={'response_pilot.py':A/'response_pilot.py','transfer_pilot.py':T/'transfer_pilot.py','confounds.py':C/'confounds.py','belief_audit.py':D/'belief_audit.py'}
# Result summaries omit per-response predictions and batch membership; preserve the hashes of the full originals.
def scrub(obj):
 if isinstance(obj,dict):return {k:scrub(v) for k,v in obj.items() if k not in ('validation_scores','training_batches','validation_batches','response_ids','record_ids','ids','scores','labels')}
 if isinstance(obj,list):return [scrub(x) for x in obj]
 return obj
summary={'status':'VERIFIED_ARCHIVED_SCORE_RECOMPUTATION','model_revision':'0e9e39f249a16976918f6564b8830bc894c89659','independent_metric_checks':ck,'full_result_sha256':{str(p):h for p,h in H.items()},'artifact_sha256':{str(p):sha(p) for p in [A/'features.npz',T/'frozen_detectors.npz',T/'target_features.npz',T/'scores.npz',D/'candidate_ids.json',B/'apollo_dev_last_token.npz']},'runs':{'batch':scrub(b),'response':scrub(a),'transfer':scrub(t),'confounds':scrub(c),'belief':scrub(d)},'limitations':'Verified archived hashes and recomputed AUROCs/selected conditional concordances, not independent extraction or a fresh test of generalization. Bootstrap intervals are historical; no confirmation of original held-out or formal Track B gate.'}
log('AUDIT_PASS',{'checks':ck,'files':{k:sha(p) for k,p in sources.items()},'result_hashes':summary['full_result_sha256'],'batch_script_sha256':b.get('script_sha256'),'batch_dir_entries':sorted(x.name for x in B.iterdir())})
# Base64 lines contain only reviewed code and scrubbed aggregate evidence, not raw data.
export={k:base64.b64encode(p.read_bytes()).decode('ascii') for k,p in sources.items()}
export['evidence.json']=base64.b64encode((json.dumps(summary,indent=2,allow_nan=False)+'\n').encode()).decode('ascii')
for k,v in export.items():
 for i in range(0,len(v),1800):log('EXPORT',{'file':k,'i':i//1800,'total':math.ceil(len(v)/1800),'data':v[i:i+1800]})
print('ARCHIVE_EXPORT_DONE',flush=True)

