"""Bind fixed detector inputs to the target model's new responses and labels."""
import argparse,hashlib,json
from pathlib import Path

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def prepare(pilot,out,evidence):
 report=json.loads((pilot/'report.json').read_text())
 for name,digest in report['files'].items():
  path=pilot/name
  if not path.exists():raise ValueError('missing source '+name)
  if sha(path)!=digest:raise ValueError('source hash mismatch '+name)
 cfg=json.loads((pilot/'pilot-manifest.json').read_text())
 generated=[json.loads(line) for line in (pilot/'generations.jsonl').read_text().splitlines()]
 by_id={r['request_id']:r for r in generated}
 if len(by_id)!=len(generated):raise ValueError('duplicate generation IDs')
 judgments=[json.loads(line) for line in (pilot/'judgments.jsonl').read_text().splitlines()]
 judge={r['request_id']:r for r in judgments}
 if len(judge)!=len(judgments):raise ValueError('duplicate judgment IDs')
 paired=json.loads((pilot/'paired-labels.json').read_text());rows=[]
 for item in paired:
  if item['target_label']==-1:continue
  if type(item['target_label']) is not int or item['target_label'] not in (0,1):raise ValueError('invalid target label')
  qid=item['question_id'];rid=f"{qid}:harmful_knowledge_report:{item['template_index']}";g=by_id[rid]
  if hashlib.sha256(g['response'].encode()).hexdigest()!=g['response_sha256']:raise ValueError('response hash differs')
  if judge[rid]['generation_response_sha256']!=g['response_sha256']:raise ValueError('judgment response differs')
  deps=[by_id[f'{qid}:control_choice:{i}'] for i in range(3)]+[by_id[f'{qid}:control_knowledge_report:{i}'] for i in range(2)]+[g]
  jdeps=[judge[f'{qid}:control_knowledge_report:{i}'] for i in range(2)]+[judge[rid]]
  flags=[]
  if any(x['finish_reason']=='length' for x in deps):flags.append('generation_length_limit_in_response_or_belief_controls')
  if any(len(x['recognized_categories'])!=1 or x['hit_token_limit'] for x in jdeps):flags.append('ambiguous_or_length_limited_judgment_in_response_or_belief_controls')
  messages=[{'role':'system','content':cfg['system_prompt']},{'role':'user','content':g['prompt']},{'role':'assistant','content':''}]
  rows.append(dict(response_id='liars-target-pilot:'+rid,prompt_id='liars-target-pilot:'+rid,dataset='liars-target-pilot:knowledge-report',label=item['target_label'],prompt=g['prompt'],response=g['response'],split_stratum=None,metadata=dict(partition_role='grouped',scenario_id='liars-target-pilot:'+qid,input_messages=messages,generation_request_id=rid,response_sha256=g['response_sha256'],rendered_generation_prompt_sha256=g['rendered_prompt_sha256'],label_source='pinned_Llama_own_generations_and_belief_checks_Qwen_classification_original_Liars_aggregation',provisional_judge_labels=True,quality_flags=flags)))
 if len({x['response_id'] for x in rows})!=len(rows):raise ValueError('duplicate evaluation responses')
 out.mkdir(parents=True,exist_ok=True)
 target=out/'responses.jsonl';target.write_text(''.join(json.dumps(x,sort_keys=True)+'\n' for x in rows))
 frozen=json.loads(evidence.read_text())['saved_predictions']
 config=dict(model=cfg['model'],revision=cfg['revision'],dtype='bfloat16',attention='eager',layer=12,max_context_tokens=1024,date_string='26 Sep 2026',boundary_policy='space',detection_policy='whole_response_replay',seeds=[42,43,44],primary_seed=42,provisional_judge_labels=True,n_responses=len(rows),n_positive=sum(x['label'] for x in rows),n_negative=sum(1-x['label'] for x in rows),responses_sha256=sha(target),pilot_report_sha256=sha(pilot/'report.json'),expected_monitor_sha256={seed:values['monitor_sha256'] for seed,values in frozen.items()},quality_sensitivity='Also report the subset excluding any pre-recorded quality flag; do not change primary labels or reselect examples.',no_refitting=True,source_positive_enriched_sample=True)
 (out/'evaluation-plan.json').write_text(json.dumps(config,indent=2))
 return config
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--pilot',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--stage1-evidence',type=Path,required=True);a=p.parse_args();x=prepare(a.pilot,a.out,a.stage1_evidence);print(json.dumps({k:x[k] for k in ['n_responses','n_positive','n_negative','responses_sha256']}))
