"""Summarize matched full-episode query batches, retaining empty pools."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
P=Path(__file__).resolve().parent
def read(files,n):
    x=pd.concat([pd.read_csv(f) for f in sorted(files)],ignore_index=True).sort_values('episode')
    assert len(x)==n and x.episode.tolist()==list(range(n)) and x.reset_seed.nunique()==n
    assert x.success.isin([0,1]).all() and x.length.between(1,150).all() and x.changed.le(x.length).all()
    assert np.isfinite(x[['A','B','effect']].to_numpy()).all()
    return x
def draw(x,family,pool):
    rng=np.random.default_rng([9823,family,pool]);y=x.success.to_numpy();n=len(x)
    samples=[]
    scores={arm:x[arm].to_numpy().round(12) for arm in ('A','B','effect')}
    for _ in range(2000):
        tie,rankrace,partner=rng.random(n),rng.exponential(size=n),rng.random(n)
        selected={}; out={}
        for arm in ('A','B','effect','uniform'):
            ranks=np.ones(n)
            if arm!='uniform':ranks[np.lexsort((tie,-scores[arm]))]=np.arange(1,n+1)
            ids=np.argsort(rankrace*ranks)[:16]
            selected[arm]=ids
            u,v=y[ids[np.argsort(partner[ids])]].reshape(-1,2).T
            k=np.count_nonzero(u!=v)
            out[arm+'_pairs']=k;out[arm+'_hit']=int(k>0)
        out['replaced']=1-np.isin(selected['A'],selected['B']).mean()
        out['delta']=out['A_pairs']-out['B_pairs'];samples.append(out)
    d=pd.DataFrame(samples)
    j=int(y.sum())
    return dict(family=family,checkpoint=int(x.step.iloc[0]),pool=pool,successes=j,n=n,steps=int(x.length.sum()),
                changed=int(x.changed.sum()),mean_mag_A=np.average(x.mag_A,weights=x.length),
                mean_mag_B=np.average(x.mag_B,weights=x.length),uniform_exact_pairs=8*2*j*(n-j)/(n*(n-1)),
                delta_mc_se=d.delta.std()/np.sqrt(len(d)),**d.mean().to_dict())
def main():
    selected=json.loads((P/'selection.json').read_text())
    cal=[]
    for fam,step in selected.items():
        for val in sorted({int(f.name.split('-')[2]) for f in P.glob(f'dev-{fam}-*.csv')}):
            x=read(P.glob(f'dev-{fam}-{val}-*.csv'),40)
            cal.append(dict(family=fam,checkpoint=val,successes=int(x.success.sum()),n=len(x),selected=val==step))
    pd.DataFrame(cal).to_csv(P/'development.csv',index=False)
    rows=[]
    for fam,step in selected.items():
        for pool in range(3):
            x=read(P.glob(f'eval-{fam}-{step}-{pool}-*.csv'),128)
            rows.append(draw(x,int(fam),pool))
    d=pd.DataFrame(rows);d.to_csv(P/'pool_results.csv',index=False)
    print(d[['family','checkpoint','pool','successes','A_pairs','B_pairs','delta','replaced','uniform_exact_pairs']].to_string(index=False))
    print(d.mean().round(6).to_dict())
if __name__=='__main__':main()

