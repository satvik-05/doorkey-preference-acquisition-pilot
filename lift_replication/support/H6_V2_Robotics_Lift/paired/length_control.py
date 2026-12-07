"""Retrospective length-only selectors using original matched selection and pairing keys."""
from pathlib import Path
import numpy as np
import pandas as pd
from summarize import read
P=Path(__file__).resolve().parent
rows=[]
for r in pd.read_csv(P/'pool_results.csv').itertuples():
    d=read(P.glob(f'eval-{r.family}-{r.checkpoint}-{r.pool}-*.csv'),128)
    rng=np.random.default_rng([9823,r.family,r.pool])
    y=d.success.to_numpy().astype(bool); length=d.length.to_numpy()
    totals=np.zeros(2)
    for _ in range(2000):
        tie,race,partner=rng.random(128),rng.exponential(size=128),rng.random(128)
        for j,key in enumerate((length,-length)):
            ranks=np.empty(128)
            ranks[np.lexsort((tie,key))]=np.arange(1,129)
            ids=np.argsort(race*ranks)[:16]
            pairs=ids[np.argsort(partner[ids])].reshape(-1,2)
            totals[j]+=np.sum(y[pairs[:,0]]!=y[pairs[:,1]])
    rows.append(dict(family=r.family,pool=r.pool,successes=r.successes,
        success_min=length[y].min() if y.any() else None,success_max=length[y].max() if y.any() else None,
        failure_min=length[~y].min(),failure_max=length[~y].max(),short_first=totals[0]/2000,long_first=totals[1]/2000))
out=pd.DataFrame(rows);out.to_csv(P/'length_control.csv',index=False); print(out.to_string(index=False))

