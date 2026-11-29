"""Rank inclusion under successive inverse-rank sampling; integrate over exponential arrival times."""
import numpy as np
from scipy.special import roots_legendre
from functools import lru_cache

@lru_cache(None)
def probabilities(n,k,order=40):
    w=1/np.arange(1,n+1)
    single=np.zeros(n)
    joint=np.zeros((n,n))
    # Even the slowest clock has rate 1/n. At 4n the chance of fewer
    # than k arrivals is negligible for both designs (k <= n/4).
    nodes,weights=roots_legendre(order)
    upper_i,upper_j=np.triu_indices(n,1)
    edges=[0,1,k/4,k/2,k,2*k,4*k,4*n]
    quadrature=[(a+(x+1)*(b-a)/2,h*(b-a)/2) for a,b in zip(edges,edges[1:]) for x,h in zip(nodes,weights)]
    for t,h in quadrature:
        q=np.exp(-t*w)
        p=-np.expm1(-t*w)
        prefix=np.zeros((n+1,k))
        suffix=np.zeros_like(prefix)
        prefix[0,0]=suffix[n,0]=1
        for i in range(n):
            prefix[i+1]=q[i]*prefix[i]
            prefix[i+1,1:]+=p[i]*prefix[i,:-1]
            j=n-i-1
            suffix[j]=q[j]*suffix[j+1]
            suffix[j,1:]+=p[j]*suffix[j+1,:-1]
        # Probability at most k-1 other clocks have rung by t.
        F=(prefix[:-1]*suffix[1:].cumsum(axis=1)[:,::-1]).sum(axis=1)
        single+=h*w*q*F
        i,j=upper_i,upper_j
        gap=-t*(w[i]-w[j])
        ratio=np.exp(gap)
        # Eliminate one Bernoulli factor from each leave-one-out CDF
        # to get P(at most k-2 arrivals excluding i,j).
        G=(F[j]-ratio*F[i])/(-np.expm1(gap))
        joint[i,j]+=h*(w[i]*q[i]*p[j]+w[j]*q[j]*p[i])*G
    joint+=joint.T.copy()
    assert abs(single.sum()-k)<1e-7, single.sum()
    assert np.max(abs(joint.sum(axis=1)-(k-1)*single))<1e-7
    return single,joint

def counts(score,y,k):
    n=len(y)
    if score is None:
        m=sum(y)
        return k*m/n,k*m*(n-m)/(n*(n-1))
    one,two=probabilities(n,k)
    ids=np.argsort(-np.round(score,12))
    groups, sizes=np.unique(-np.round(score[ids],12),return_counts=True)
    starts=np.r_[0,sizes.cumsum()[:-1]]
    m=np.add.reduceat(np.asarray(y,dtype=int)[ids],starts)
    frac=np.repeat(m/sizes,sizes)
    first=one@frac
    # Average over every rank permutation within score ties.
    second=frac@(two@frac)
    for start,size,s in zip(starts,sizes,m):
        if size>1 and 0<s<size:
            sl=slice(start,start+size)
            second+=(s*(s-1)/(size*(size-1))-(s/size)**2)*two[sl,sl].sum()
    return first,first-second/(k-1)

