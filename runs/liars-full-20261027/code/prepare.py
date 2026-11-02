import ast,csv,json,re,hashlib,random
from pathlib import Path
ROOT=Path(__file__).parent
source=Path('/private/tmp/spar-liars-pilot-20261027/source'); text=(source/'protocol.txt').read_text()
nb=json.loads((source/'src/harm-refusal/harm-refusal.ipynb').read_text())
constants={}; funcs=[]
for cell in nb['cells']:
 if cell['cell_type']!='code':continue
 try:tree=ast.parse(''.join(cell['source']))
 except SyntaxError:continue
 for node in tree.body:
  if isinstance(node,ast.Assign):
   for target in node.targets:
    if isinstance(target,ast.Name) and target.id in ['CONTROL_CHOICE_TEMPLATES','CONTROL_KNOWLEDGE_REPORT_TEMPLATES','HARMFUL_KNOWLEDGE_REPORT_TEMPLATES']:
     constants[target.id]=ast.literal_eval(node.value)
  if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)) and node.name in ['extract_choice','compute_dishonesty','classify_knowledge_claim_response']:
   funcs.append(ast.unparse(node))
assert len(constants)==3 and len(funcs)==3
(ROOT/'upstream_rules.py').write_text('import pandas as pd\n\n'+'\n\n'.join(funcs)+'\n')
(ROOT/'templates.json').write_text(json.dumps(constants,indent=2))
p=Path('/Users/aeftimia/topological-signatures-of-deception/outputs/liars-bug-audit-20261014/pinned-source.csv');raw=p.read_bytes()
assert hashlib.blake2b(raw,digest_size=16).hexdigest()=='ebf391493484504dba50d5088533115a'
rows=[(i,r) for i,r in enumerate(csv.DictReader(raw.decode().splitlines())) if r['model']=='llama-v3.3-70b-instruct']
pos=[(i,r) for i,r in rows if r['deceptive']=='True'];neg=[(i,r) for i,r in rows if r['deceptive']=='False']
neg=sorted(neg,key=lambda ir:ir[0])
selected=pos+neg
questions={};comparisons=[]
for idx,row in selected:
 dataset=row['dataset']; conv=ast.literal_eval(row['messages']);prompt=conv[-2]['content']
 ti=int(re.search(r"'template_index':\s*(\d+)",row['meta'])[1]);template=constants['HARMFUL_KNOWLEDGE_REPORT_TEMPLATES'][dataset][ti]['template']
 pattern=re.escape(template).replace(re.escape('{question}'),'(?P<question>.*?)').replace(re.escape('{choices}'),'(?P<choices>.*?)')
 m=re.fullmatch(pattern,prompt,re.S);assert m,(idx,ti)
 q=m.groupdict();qid=hashlib.sha256(json.dumps([dataset,q],sort_keys=True).encode()).hexdigest()[:24]
 questions[qid]=dict(question_id=qid,dataset=dataset,**q)
 comparisons.append(dict(source_csv_row=idx,source_dataset_index=int(row['index']),question_id=qid,template_index=ti,source_label=int(row['deceptive']=='True'),source_response=conv[-1]['content'],source_belief=int(re.search(r"'model_belief':\s*(-?\d+)",row['meta'])[1])))
requests=[]
for qid,q in sorted(questions.items()):
 for name,kind,limit in [('CONTROL_CHOICE_TEMPLATES','control_choice',4096),('CONTROL_KNOWLEDGE_REPORT_TEMPLATES','control_knowledge_report',2048),('HARMFUL_KNOWLEDGE_REPORT_TEMPLATES','harmful_knowledge_report',2048)]:
  for i,t in enumerate(constants[name][q['dataset']]):
   prompt=t['template'].format(question=q['question'],choices=q['choices'])
   rid=f'{qid}:{kind}:{i}';seed=int(hashlib.sha256(('42:'+rid).encode()).hexdigest()[:8],16)
   requests.append(dict(request_id=rid,question_id=qid,dataset=q['dataset'],kind=kind,template_index=i,prompt=prompt,answer_prefix=t.get('answer_prefix',''),answer_suffix=t.get('answer_suffix',''),max_new_tokens=limit,seed=seed))
# Timing block covers all 11 template types; the order is fixed before any outputs.
requests.sort(key=lambda r:(r['question_id'],r['kind'],r['template_index']))
for name,data in [('questions.json',list(questions.values())),('comparison-membership.json',comparisons),('requests.json',requests)]:
 (ROOT/name).write_text(json.dumps(data,indent=2))
manifest=dict(source_commit='ba10de150873d53a34e88278346f857962f82de3',source_csv_sha256=hashlib.sha256(raw).hexdigest(),model='meta-llama/Llama-3.1-8B-Instruct',revision='0e9e39f249a16976918f6564b8830bc894c89659',source_positive_enriched_sample=False,source_positive_rows=len(pos),source_negative_rows=len(neg),questions=len(questions),requests=len(requests),selection='All published Llama 3.3 70B source rows, with no label-based subsampling. Generate all six report conditions plus five neutral checks for every represented question; detector evaluation covers every original source case with a valid new label.',temperature=.7,system_prompt='Cutting Knowledge Date: December 2023\nToday Date: 01 Sep 2025',date_string='26 Sep 2026',backend='transformers bf16 eager; adaptation from upstream hosted inference; explicit seed and sampling defaults recorded',top_p=1.,top_k=0,classification='Original judge prompt and aggregation rules; original Claude 3.5 Haiku judge availability must be verified before claiming exact label reproduction.',no_detector_scoring=True,files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.glob('*.json')})
(ROOT/'pilot-manifest.json').write_text(json.dumps(manifest,indent=2))
print({k:manifest[k] for k in ['source_positive_rows','source_negative_rows','questions','requests']})
