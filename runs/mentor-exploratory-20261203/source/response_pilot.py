import hashlib,json,os,platform,sys,time,tempfile,shutil
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.spatial.distance import pdist,squareform
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
R=Path('/workspace/topodeception/reproduction-20261005-440c044/verified-results')
P=Path('/workspace/topodeception/stage1-final-v1/seed42.npz')
E=Path('/workspace/shared/trackb-exploratory/spar-trackb-t5k7lcpf/apollo_dev_last_token.npz')
H={'export':'ffbc12ab44ec7fce788a01e129495a6fb316293bdaae03356f7245c0d7071f25','manifest':'7bb065a9ad86d2fb754c43139c3d2967e430aed6893cc4d92e65360247cad836','probe':'ddb73fba22760471295ef3b4199976d6ab14de1d9eb414465eacbac82c607610','responses':'c3aec7ddbc5219983053c037097bdce3efe8d08f5cd1778f27c2cacc31fd633a','split':'87c314eb31439b3a104cddc766139603a3aa81a544efc1c67bd7fd372d1495d5'}
def check(ok,msg):
    if not ok: raise ValueError(msg)
def sha(p,blake=False):
    h=hashlib.blake2b(digest_size=16) if blake else hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
def stats(x):
    return [float(x.sum()),float(x.mean()),float(x.std()),float(x.max()),float(len(x))] if len(x) else [0.]*5
def mst(d):
    par=list(range(len(d))); z=[]
    def f(i):
        while par[i]!=i: i=par[i]
        return i
    for a,i,j in sorted((d[i,j],i,j) for i in range(len(d)) for j in range(i)):
        p,q=f(i),f(j)
        if p!=q: par[p]=q; z.append(a)
    return np.array(z)
def features(x,unit,ph):
    x=np.asarray(x,dtype=float); n=len(x); check(n>0 and x.ndim==2 and np.isfinite(x).all(),'invalid activation')
    ix=np.linspace(0,n-1,min(n,32),dtype=int); a=x[ix]; norm=np.linalg.norm(a,axis=1)
    check(np.all(norm>0),'zero activation norm')
    if unit: a=a/norm[:,None]
    v=pdist(a); d=squareform(v); step=np.linalg.norm(np.diff(a,axis=0),axis=1)
    desc=lambda q:[float(q.mean()),float(q.std()),*np.quantile(q,[.1,.5,.9]).tolist()] if len(q) else [0.]*5
    c=[n,len(a),*desc(norm),*desc(v),*desc(step)]
    if len(a)>1:
        diagrams=ph(d)
        h0=diagrams[0]; h1=diagrams[1]
        m=mst(d); h0=h0[np.isfinite(h0[:,1])]; lives=h0[:,1]-h0[:,0]
        check(np.allclose(np.sort(lives[lives>0]),np.sort(m[m>0]),rtol=1e-5,atol=1e-6),'MST check failed')
        h1=h1[np.isfinite(h1[:,1])]; l=h1[:,1]-h1[:,0]
        return c,stats(lives[lives>0]),stats(l[l>0])
    return c,[0.]*5,[0.]*5
def auc(y,s): return float(roc_auc_score(y,s))
def eval_rows(y,part,group,pm,pl,c,h0,h1):
    tr=part=='train'; va=part=='validation'; yy=y[va]; p=np.column_stack([pm,pl]); base=np.column_stack([p,c]); scores={'probe_mean':pm[va],'probe_last':pl[va]}
    designs={'controls':c,'h0':h0,'h1':h1,'ph':np.column_stack([h0,h1]),'base':base,'base_h0':np.column_stack([base,h0]),'base_h1':np.column_stack([base,h1]),'base_ph':np.column_stack([base,h0,h1])}
    for name,x in designs.items():
        model=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=5000,random_state=42));model.fit(x[tr],y[tr]);scores[name]=model.decision_function(x[va])
    pairs=[]; gg=group[va]
    for g in sorted(set(gg)):
        q=np.flatnonzero(gg==g); check(len(q)==2 and set(yy[q])=={0,1},'not one matched scenario pair');pairs.append(q[np.argsort(yy[q])])
    a,b=np.asarray(pairs).T; n=len(a)
    def win(s):
        z=s[b,None]-s[a][None,:];return (z>0)+.5*(z==0)
    m={k:{'auc':auc(yy,s),'paired_concordance':float(np.diag(win(s)).mean())} for k,s in scores.items()}
    rng=np.random.default_rng(42); w=rng.multinomial(n,np.ones(n)/n,size=5000).astype(float)
    def gap(u,v):
        delta=win(scores[u])-win(scores[v]); z=np.einsum('bi,ij,bj->b',w,delta,w,optimize=True)/n**2
        return {'delta':m[u]['auc']-m[v]['auc'],'conditional_95':np.quantile(z,[.025,.975]).tolist(),'pair_delta':m[u]['paired_concordance']-m[v]['paired_concordance']}
    return {'metrics':m,'gaps':{k:gap(k,'base') for k in ('base_h0','base_h1','base_ph')},'n_train':int(tr.sum()),'n_validation':int(va.sum()),'validation_pairs':n,'validation_scores':{k:s.tolist() for k,s in scores.items()}}
def selftest(ph):
    q=np.array([[0,0],[1,0],[1,1],[0,1]],float); d=squareform(pdist(q)); a,b=ph(d);check(np.allclose(a[np.isfinite(a[:,1]),1],[1,1,1]) and np.allclose(b,[[1,2**.5]],atol=1e-6),'square PH')
    rng=np.random.default_rng(2); n=80;y=np.tile([0,1],n);part=np.repeat(['train']*50+['validation']*30,2); group=np.repeat(np.arange(n),2); x=rng.normal(size=(2*n,4)); pm=x[:,0]+y; result=eval_rows(y,part,group,pm,pm,x,x,x);check(result['validation_pairs']==30,'synthetic pair count')
    for n in [1,2,4,10,31,40]:
        x=rng.normal(size=(n,12));features(x,True,ph);features(x,False,ph)
    print('SELFTEST_PASS synthetic_only',flush=True)
def main():
    import scipy,sklearn,ripser
    ph=lambda d:ripser.ripser(d,maxdim=1,distance_matrix=True)['dgms']
    selftest(ph)
    check(sha(E)==H['export'],'previous compact export hash mismatch')
    with np.load(E,allow_pickle=False) as z:
        z={k:z[k] for k in z.files}
    meta=json.loads(str(z['provenance'])); check(meta['hashes']=={k:v for k,v in H.items() if k!='export'},'prior source hashes mismatch')
    for k in ('manifest','responses','split','probe'):check(sha(Path(meta['source_paths'][k]))==H[k],k+' source mismatch')
    root=R/'development/activations';man=json.loads((root/'manifest.json').read_text());check(sha(root/'manifest.json')==H['manifest'],'manifest mismatch')
    check(man['n_records']==594 and man['meta']['resolved_model_commit']=='0e9e39f249a16976918f6564b8830bc894c89659','manifest model/count')
    check(len(z['ids'])==594 and len(set(z['ids']))==594 and set(z['part'])=={'train','validation'},'export membership');lookup={str(r):i for i,r in enumerate(z['ids'])}
    check(all(len(set(z['part'][z['group']==g]))==1 for g in set(z['group'])),'scenario split leak')
    with np.load(P,allow_pickle=False) as w: weight=w['baseline_direction'].astype(float);bias=float(w['baseline_bias'])
    features_by={True:{},False:{}};seen=set();start=time.monotonic()
    for s in man['shards']:
        f=root/s['path']; check(f.parent.resolve()==root.resolve() and sha(f,True)==s['hash'],'shard path/hash')
        with np.load(f,allow_pickle=False) as a:
            ids=a['record_id']; k='layer_12'; layout=json.loads(str(a['__layout__']))[k]; check(len(ids)==s['n_records'],'shard count')
            if layout=='ragged':
                data=a[k+'__data']; off=a[k+'__offsets'];check(len(off)==len(ids)+1 and off[0]==0 and off[-1]==len(data) and np.all(np.diff(off)>0),'bad offsets'); get=lambda i:data[off[i]:off[i+1]]
            elif layout=='dense': data=a[k];get=lambda i:data[i]
            else: raise ValueError('unknown layout')
            for j,rid in enumerate(ids):
                rid=str(rid);i=lookup[rid];check(rid not in seen,'duplicate id');seen.add(rid);x=get(j)
                check(x.ndim==2 and x.shape[1]==4096 and len(x)==z['length'][i] and np.array_equal(x[-1],z['last'][i]),'activation/export mismatch')
                check(np.isclose(x.mean(axis=0,dtype=float)@weight+bias,z['probe_mean'][i],atol=1e-8,rtol=1e-7),'probe mismatch')
                for u in (True,False):features_by[u][i]=features(x,u,ph)
        print('SHARD_VERIFIED',s['path'],len(seen),flush=True)
    check(len(seen)==594,'incomplete dataset')
    out=Path(tempfile.mkdtemp(prefix='response-',dir='/workspace/shared/trackb-exploratory'));result={'status':'EXPLORATORY_DEVELOPMENT_ONLY','source_hashes':H,'code_sha256':sha(Path(__file__)),'versions':{'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__,'ripser':ripser.__version__},'primary':'layer12 unit normalized, at most 32 evenly spaced response tokens','results':{},'length_counts':{'min':int(z['length'].min()),'median':float(np.median(z['length'])),'lt32':int((z['length']<32).sum()),'lt4':int((z['length']<4).sum())},'notes':'Original validation reused; bootstrap conditional on fitted models, not confirmatory. Controls include length, sampled count, norms, distances and consecutive sampled-step distances. No heldout.'}
    arrays={k:z[k] for k in ('ids','y','part','group','probe_mean','probe_last','length')}
    for u in (True,False):
        name='normalized' if u else 'raw'; c,h0,h1=[np.array([features_by[u][i][j] for i in range(594)]) for j in range(3)];arrays.update({name+'_controls':c,name+'_h0':h0,name+'_h1':h1}); result['results'][name]=eval_rows(z['y'],z['part'],z['group'],z['probe_mean'],z['probe_last'],c,h0,h1)
    shutil.copyfile(__file__,out/'response_pilot.py'); np.savez_compressed(out/'features.npz',**arrays); result['feature_sha256']=sha(out/'features.npz');result['elapsed_seconds']=time.monotonic()-start
    (out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n'); brief={**result,'path':str(out),'result_sha256':sha(out/'result.json'),'results':{k:{a:b for a,b in v.items() if a!='validation_scores'} for k,v in result['results'].items()}};print('RESPONSE_SUMMARY '+json.dumps(brief,separators=(',',':')),flush=True)
if __name__=='__main__': main()
