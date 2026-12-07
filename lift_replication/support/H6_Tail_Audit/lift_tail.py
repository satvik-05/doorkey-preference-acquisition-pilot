from pathlib import Path
import numpy as np
import pandas as pd
from exact import counts
P=Path(__file__).resolve().parent
R=P.parent/'H6_V2_Robotics_Lift/paired'
def report(traces):
    rows=[];phase=[]
    for pool,g in traces.groupby('pool'):
        g=g.sort_values('episode')
        y=g.success.to_numpy(bool)
        lengths=g.length.to_numpy()
        a=[np.fromstring(s,sep=' ') for s in g.trace]
        np.testing.assert_array_equal([len(v) for v in a],lengths)
        full=np.array([v.mean() for v in a])
        archive=pd.concat([pd.read_csv(f) for f in R.glob(f'eval-927-100-{pool}-*.csv')]).sort_values('episode')
        np.testing.assert_allclose(archive.A,full,atol=1e-9,rtol=0)
        for name,score in [('uniform',None),('full',full),('B',archive.B.to_numpy()),('effect',archive.effect.to_numpy()),('first25',g.prefix25.to_numpy())]:
            rows.append((pool,name,0,*counts(score,y,16)))
        for outcome in [False,True]:
            for threshold in [50,100]:
                sub=[v for v,b in zip(a,y) if b==outcome and len(v)>=threshold]
                phase.append((pool,outcome,threshold,len(sub),np.mean([v[:50].mean() for v in sub]),np.mean([v[-50:].mean() for v in sub])))
        rng=np.random.default_rng([14402,pool])
        for assignment in range(128):
            lens=rng.choice(lengths[y],len(y))
            for name,first in [('first_duration',True),('last_duration',False)]:
                score=np.array([v.mean() if hit else (v[:l] if first else v[-l:]).mean() for v,l,hit in zip(a,lens,y)])
                rows.append((pool,name,assignment,*counts(score,y,16)))
    d=pd.DataFrame(rows,columns=['pool','method','duration_assignment','selected_goals','strict_pairs'])
    d.to_csv(P/'lift.csv',index=False)
    pd.DataFrame(phase,columns=['pool','success','minimum_length','episodes','first50','last50']).to_csv(P/'lift_phases.csv',index=False)
    print(d.groupby(['pool','method']).strict_pairs.mean().unstack().round(4))
if __name__=='__main__':report(pd.read_csv(R/'tail_traces.csv'))
