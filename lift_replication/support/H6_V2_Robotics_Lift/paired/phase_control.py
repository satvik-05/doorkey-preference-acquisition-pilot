"""Summarize retrospectively reconstructed scores from verified rollouts."""
from pathlib import Path
import numpy as np
import pandas as pd
from summarize import read
P=Path(__file__).resolve().parent
def summarize():
    replay=pd.read_csv(P/'phase_replay.csv')
    rows=[]
    for pool,g in replay.groupby('pool'):
        x=read(P.glob(f'eval-927-100-{pool}-*.csv'),128)
        g=g.sort_values('episode')
        assert len(g)==128 and g.length.min()>=25
        np.testing.assert_allclose(x.A,g.full,atol=1e-9,rtol=0)
        y=g.success.to_numpy().astype(bool); p=g.prefix25.to_numpy()
        rng=np.random.default_rng([9823,927,pool]); counts=[]
        for _ in range(2000):
            tie,race,partner=rng.random(128),rng.exponential(size=128),rng.random(128)
            rank=np.empty(128);rank[np.lexsort((tie,-p.round(12)))]=np.arange(1,129)
            ids=np.argsort(race*rank)[:16]
            ij=ids[np.argsort(partner[ids])].reshape(-1,2)
            counts.append((y[ij[:,0]]!=y[ij[:,1]]).sum())
        r=dict(pool=pool,strict_pairs_prefix=np.mean(counts),
               full_gap=g.full[y].mean()-g.full[~y].mean(),prefix_gap=p[y].mean()-p[~y].mean())
        for name,mask in [('success',y),('failure',~y)]:
            d=g[mask]
            r[name+'_grasp_step_fraction']=d.grasp_ticks.sum()/d.length.sum()
            r[name+'_grasp_score_per_step']=d.grasp_sum.sum()/d.grasp_ticks.sum() if d.grasp_ticks.sum() else None
            r[name+'_other_score_per_step']=d.other_sum.sum()/(d.length-d.grasp_ticks).sum()
        rows.append(r)
    result=pd.DataFrame(rows);result.to_csv(P/'phase_control.csv',index=False);print(result.round(3).to_string(index=False))
if __name__=='__main__':summarize()

