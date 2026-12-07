"""Acquire eight disjoint success-vs-failure queries per draw, without oracle access in selection."""
from pathlib import Path
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parent
rows=[]
for seed in range(7201,7205):
    data=pd.read_csv(root/f'rollouts_{seed}.csv')
    n=len(data); assert n==32 and data.episode.nunique()==32
    y=data.success.to_numpy()
    rng=np.random.default_rng([9301,seed])
    samples=[]
    for draw in range(2000):
        tie, race, partner=rng.random(n),rng.exponential(size=n),rng.random(n)
        ids={}; row={}
        for arm in ('raw','effect','uniform'):
            rank=np.ones(n)
            if arm!='uniform':
                rank[np.lexsort((tie,-data[arm].to_numpy().round(12)))]=np.arange(1,n+1)
            selected=np.argsort(race*rank)[:16]
            ids[arm]=selected
            pairs=selected[np.argsort(partner[selected])].reshape(-1,2)
            count=int(np.sum(y[pairs[:,0]]!=y[pairs[:,1]]))
            row[arm+'_pairs']=count;row[arm+'_coverage']=int(count>0)
        row['churn']=1-len(set(ids['raw']) & set(ids['effect']))/16
        samples.append(row)
    rows.append(dict(pool=seed,successes=int(y.sum()),episodes=n,**pd.DataFrame(samples).mean().to_dict()))
result=pd.DataFrame(rows)
result.to_csv(root/'acquisition.csv',index=False)
print(result.to_string(index=False))

