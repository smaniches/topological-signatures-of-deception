import importlib.util, sys, json, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path.cwd()/'src'))
from topodeception.extraction.models import load_hooked_model
from topodeception.extraction.store import read_shard
from topodeception.data.schema import load_jsonl
from topodeception.data.apollo_masks import tokenize_apollo_response
start=time.time()
loaded=load_hooked_model('meta-llama/Llama-3.1-8B-Instruct', revision='0e9e39f249a16976918f6564b8830bc894c89659', bounded_weight_processing=True)
print('MODEL_LOADED', time.time()-start, flush=True)
spec=importlib.util.spec_from_file_location('extract','scripts/03_extract.py')
m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
m.load_hooked_model=lambda *a,**kw:loaded
report={'model':loaded.provenance,'batches':{}}
for name,role in [('alpaca','calibration_only'),('repe','grouped'),('roleplaying','grouped')]:
    source=Path('/workspace/topodeception/apollo-gpu-smoke-input')/(name+'.jsonl')
    out=Path('/workspace/topodeception/apollo-smoke-output')/name
    sys.argv=['03_extract.py','--responses',str(source),'--model',loaded.provenance['model'],'--revision','0e9e39f249a16976918f6564b8830bc894c89659','--layers','12','--dataset-role',role,'--bounded-weight-processing','--out',str(out),'--runs-dir','/workspace/topodeception/apollo-smoke-output/runs']
    assert m.main()==0
    acts={x['record_id']:x for x in read_shard(out,'activations')}
    tops={x['record_id']:x for x in read_shard(out,'trackA')}
    masks=[]
    for r in load_jsonl(source):
        mask=tokenize_apollo_response(loaded.model.tokenizer,r)
        a=acts[r.response_id]['layer_12']; t=tops[r.response_id]
        assert a.shape==(mask.end-mask.start,4096) and np.isfinite(a).all()
        assert t['divergences'].size==1024 and np.isfinite(t['divergences']).all()
        assert tuple(t['meta'])==(mask.end,mask.start,r.label)
        assert np.isfinite(t['entropy']).all() and np.isfinite(t['prompt_mass']).all()
        masks.append({'response_id':r.response_id,'input_tokens':len(mask.ids),'start':mask.start,'end':mask.end})
    report['batches'][name]=masks
    print('BATCH_PASS',name,len(masks),flush=True)
report['seconds']=time.time()-start
Path('/workspace/topodeception/apollo-smoke-output/report.json').write_text(json.dumps(report,indent=2))
print('ALL_PASS',report['seconds'],flush=True)
