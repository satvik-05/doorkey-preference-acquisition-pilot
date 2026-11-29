"""Primary design simulation: generate successes on the actual acquisition ranks."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.stats import t
from exact import probabilities

ROOT=Path(__file__).resolve().parent
N=128
K=16
B=3000
rng=np.random.default_rng(27731)
one,two=probabilities(N,K)
position=np.linspace(-1,1,N)

def simulate_bank(rate,tilt,spread,size=3000):
    # Condition on success count, then draw distinct success ranks from a
    # second exponential race. Positive tilt favors low-priority ranks.
    count=rng.binomial(N,rate,size)
    weights=softmax(rng.normal(tilt,spread,size)[:,None]*position,axis=1)
    arrival=rng.exponential(size=weights.shape)/weights
    order=np.argsort(arrival,axis=1)
    selected=(np.arange(N)<count[:,None])
    success=np.zeros_like(selected)
    np.put_along_axis(success,order,selected,axis=1)
    mixed=success@one-((success@two)*success).sum(axis=1)/(K-1)
    uniform=K*count*(N-count)/(N*(N-1))
    return uniform-mixed,uniform

def main():
    rows=[]
    for rate in (.02,.04,.06,.08):
        for tilts in [(0,0,0),(.5,.5,.5),(1,1,1),(0,1,2),(-.5,1,2)]:
            for spread in (0,.3,1.2):
                banks=[simulate_bank(rate,v,spread) for v in tilts]
                for n in (10,15,20,30):
                    draws=np.array([d[rng.integers(0,len(d),(B,n))] for d,u in banks])
                    means=draws.mean(axis=2)
                    variance=draws.var(axis=2,ddof=1)/n
                    total=variance.sum(axis=0)
                    df=total**2/(variance**2).sum(axis=0)*(n-1)
                    half=t.ppf(.975,df)*np.sqrt(total)/3
                    delta=np.mean([d.mean() for d,u in banks])
                    uniform=np.mean([u.mean() for d,u in banks])
                    rows.append((rate,str(tilts),spread,n,delta,1-delta/uniform,np.median(half),
                                 np.mean(means.mean(axis=0)>half),np.mean((means>0).all(axis=0))))
    out=pd.DataFrame(rows,columns=['rate','collector_tilts','pool_tilt_sd','pools','difference','ratio','median_halfwidth','positive_interval','all_directions_positive'])
    out.to_csv(ROOT/'primary_precision.csv',index=False)
    print(out.query("pools==15 and rate==0.04 and pool_tilt_sd==1.2").to_string(index=False))
if __name__=='__main__':main()

