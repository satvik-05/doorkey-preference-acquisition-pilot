"""Repeated matched query draws conditional on archived episode pools; no policy fitting."""
from pathlib import Path
import csv, hashlib, json
import numpy as np

def paired(score,k,tie,race,partner):
    if score is None: weights=np.ones(len(tie))
    else:
        order=np.lexsort((tie,-np.round(score,12)))
        weights=np.empty(len(tie));weights[order]=1/np.arange(1,len(tie)+1)
    ids=np.argsort(race/weights)[:2*k]
    return ids[np.argsort(partner[ids])].reshape(-1,2)

def counts(r,ij):
    x,y=r[ij].T
    return [int((r[ij]>0).sum()),int((x!=y).sum()),int(((x>0)!=(y>0)).sum()),int(((x>0)&(y>0)&(x!=y)).sum())]

def run(src,out,M=2000):
    meta=json.loads((src/'manifest.json').read_text())
    seedlist=meta['seeds'];k=meta['labels']
    if src.resolve()==out.resolve() or src.resolve() in out.resolve().parents:raise ValueError('Separate output required')
    out.mkdir(exist_ok=True,parents=True);rows=[];summary=[];hashes={}
    for s in seedlist:
        folder=src/f'seed_{s}';p=folder/'scores.npz';hashes[str(s)]=hashlib.sha256(p.read_bytes()).hexdigest()
        with np.load(p) as f:r=f['utility'];scores=f['score']
        n=len(r);assert n==meta['eligible_episodes'] and 2*k<=n and scores.shape==(n,4)
        assert np.allclose(scores[:,2],scores[:,3])
        # Fail closed if the local algorithm fails to reconstruct any archived original pair.
        rng=np.random.default_rng(np.random.SeedSequence([s,41000,3]))
        args=(k,rng.random(n),rng.exponential(size=n),rng.random(n))
        for a,sc in zip('ABCD',[scores[:,0],scores[:,1],scores[:,2],None]):
            with np.load(folder/f'queries_{a}.npz') as f:
                ij=paired(sc,*args);np.testing.assert_array_equal(ij,f['ids'])
                np.testing.assert_array_equal((1+np.sign(r[ij[:,0]]-r[ij[:,1]]))/2,f['y'])
        rng=np.random.default_rng(np.random.SeedSequence([s,62026,6]))
        names=['successes','nonties','success_vs_failure','different_speed_successes']
        seedrows=[]
        for j in range(M):
            args=(k,rng.random(n),rng.exponential(size=n),rng.random(n))
            a,b=[paired(scores[:,i],*args) for i in (0,1)]
            ca,cb=counts(r,a),counts(r,b)
            row=dict(seed=s,draw=j,replaced_fraction=1-len(np.intersect1d(a,b))/(2*k))
            for name,x,y in zip(names,ca,cb):row.update({name+'_A':x,name+'_B':y,name+'_delta':y-x})
            seedrows.append(row)
        rows.extend(seedrows);sr=dict(seed=s,draws=M,mean_replaced_pct=100*np.mean([z['replaced_fraction'] for z in seedrows]))
        for name in names:
            delta=np.array([z[name+'_delta'] for z in seedrows]);sr.update({
                name+'_A':np.mean([z[name+'_A'] for z in seedrows]),name+'_B':np.mean([z[name+'_B'] for z in seedrows]),
                name+'_mean_delta':delta.mean(),name+'_MC_SE':delta.std(ddof=1)/np.sqrt(M),
                name+'_draw_p05':np.quantile(delta,.05),name+'_draw_p95':np.quantile(delta,.95),
                name+'_fraction_negative':np.mean(delta<0)})
        summary.append(sr)
    for name,data in [('per_pool',summary),('matched_draws',rows)]:
        with (out/(name+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)
    (out/'design.json').write_text(json.dumps(dict(draws_per_pool=M,seeds=seedlist,k=k,score_hashes=hashes,
        primary='B minus A non-tied comparisons per budget',scope='Fixed pools. Draw percentiles are not intervals over new replay seeds.'),indent=2))
    return summary
