"""Retrospective change-of-variables sensitivity on the original paired replay."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from summarize import read
P=Path(__file__).resolve().parent
original=pd.read_csv(P/'pool_results.csv')
rows=[]
checks=[]
for item in original.itertuples():
    x=read(P.glob(f'eval-{item.family}-{item.checkpoint}-{item.pool}-*.csv'),128)
    # d = B - A = -(1-h)log(1.75) - h log(.25), with h a multiple of 1/T.
    h=(x.B-x.A+np.log(1.75))/np.log(7)
    ticks=np.rint(h*x.length)
    np.testing.assert_allclose(h*x.length,ticks,atol=1e-8,rtol=0)
    assert ((ticks>=0)&(ticks<=x.length)).all()
    h=ticks/x.length
    scores={str(c): (x.A-(1-h)*np.log1p(c)-h*np.log1p(-c)).to_numpy() for c in (0.,.25,.5,.75)}
    np.testing.assert_allclose(scores['0.75'],x.B,atol=1e-10,rtol=0)
    scores['effect']=x.effect.to_numpy()
    y=x.success.to_numpy().astype(bool)
    rng=np.random.default_rng([9823,item.family,item.pool])
    results={arm:[] for arm in [*scores,'uniform']}
    for draw in range(2000):
        tie,race,partner=rng.random(128),rng.exponential(size=128),rng.random(128)
        for arm in results:
            rank=np.ones(128)
            if arm!='uniform':rank[np.lexsort((tie,-scores[arm].round(12)))]=np.arange(1,129)
            ids=np.argsort(race*rank)[:16]
            if arm=='0.0':base=ids
            pairs=ids[np.argsort(partner[ids])].reshape(-1,2)
            count=(y[pairs[:,0]]!=y[pairs[:,1]]).sum()
            results[arm].append([count,count>0,1-np.isin(base,ids).mean()])
    for arm,sample in results.items():
        counts,hits,churn=np.mean(sample,axis=0)
        ranks=rankdata(-scores[arm].round(12)) if arm!='uniform' else np.full(128,64.5)
        rows.append(dict(family=item.family,pool=item.pool,successes=y.sum(),arm=arm,
                         mean_success_rank=ranks[y].mean() if y.any() else np.nan,
                         median_success_rank=np.median(ranks[y]) if y.any() else np.nan,
                         pairs=counts,coverage=hits,churn=churn))
        if arm in ('0.0','0.75','uniform','effect'):
            prefix={'0.0':'A','0.75':'B'}.get(arm,arm)
            np.testing.assert_allclose(counts,getattr(item,prefix+'_pairs'))
    checks.append(dict(family=item.family,pool=item.pool,observed=item.uniform_pairs,exact=item.uniform_exact_pairs,
                       mc_se=np.std(np.array(results['uniform'])[:,0],ddof=1)/np.sqrt(2000)))
d=pd.DataFrame(rows);d.to_csv(P/'dose_rank_audit.csv',index=False)
pd.DataFrame(checks).to_csv(P/'uniform_audit.csv',index=False)
print(d[d.successes>0].groupby('arm')[['mean_success_rank','pairs','coverage','churn']].mean().round(4))
print(d[(d.successes>0)&d.arm.isin(['0.0','0.75'])][['pool','arm','mean_success_rank','median_success_rank']])

