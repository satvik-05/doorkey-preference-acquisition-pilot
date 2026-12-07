from pathlib import Path
import numpy as np
import pandas as pd
from exact import counts,probabilities
P=Path(__file__).resolve().parent
rng=np.random.default_rng(31975)
one,_=probabilities(128,16)
hits=np.zeros(128)
for _ in range(100):
    ids=np.argpartition(rng.exponential(size=(2000,128))*np.arange(1,129),15,axis=1)[:,:16]
    hits+=np.bincount(ids.ravel(),minlength=128)
print("invariant",one.sum(),"spots",[(r,one[r-1],hits[r-1]/200000) for r in [1,34,64,128]],flush=True)
root=P.parent/'H6_Action_Equivalence/results'
rows=[]
for group,pools in [('doorkey_bottleneck_planning',range(700,712)),('milestone_teacher',range(800,824))]:
    for pool in pools:
        logs=[]; outcomes=[]
        for f in sorted((root/group/f'pool_{pool}').glob('shard_*.npz')):
            with np.load(f) as z:
                logs.extend(np.split(z['logp'][:,:2],z['length'].cumsum()[:-1]))
                outcomes.extend(z['utility']>0)
        y=np.array(outcomes)
        assert len(y)==1024
        rng=np.random.default_rng([14402,pool])
        durations=[len(a) for a,v in zip(logs,y) if v]
        lengths=rng.choice(durations or [360],len(y))
        for phase in ['full','first','last','uniform']:
            if phase!='uniform':
                score=np.array([(a if phase=='full' or v else (a[:l] if phase=='first' else a[-l:])).mean(axis=0) for a,v,l in zip(logs,y,lengths)])
            for arm in range(1 if phase=='uniform' else 2):
                s,p=counts(None if phase=='uniform' else score[:,arm],y,256)
                rows.append((pool,phase,'AB'[arm] if phase!='uniform' else 'U',y.sum(),s,p))
d=pd.DataFrame(rows,columns=['pool','phase','arm','goals','selected_goals','strict_pairs'])
d.to_csv(P/'doorkey.csv',index=False)
print(d.groupby([d.pool//100,'phase','arm']).strict_pairs.mean())
