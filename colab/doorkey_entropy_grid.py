"""Fixed 4x4 grid on an exact native transition table for the route collectors."""
import copy
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from bottleneck_learning import write_rows
from bottleneck_planning import H, LABELS, MASTER, choice, evaluate
from bottleneck_rollouts import prescription
from full_episode_completion import sampling_keys
from h6_env import new_env, reset, state
from h6_run import fit, generator, npz, savejson
from matched_native_baseline import interval
from query_audit_v6 import paired

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"results/entropy_grid"
N = 1024
RATES = (1/4096,1/1024,1/256,1/64)
CONCENTRATIONS = (.5,.75,.95,.999)


def transitions(layouts):
    """Each native route edge advances one index; waiting aliases self-loop physically."""
    starts, cores, gates, aliases, terminal = [], [], [], [], []
    env = new_env()
    for layout in layouts:
        starts.append(len(cores))
        objects = reset(env,layout)
        for t in range(H):
            core = state(env,*objects)[:-1]
            action, waits = prescription(core)
            for alias in waits:
                clone, obj = copy.deepcopy((env,objects))
                _,r,end,cut,_ = clone.step(alias)
                assert state(clone,*obj)==(*core,t+1) and r==0 and not end and not cut
                clone.close()
            _,r,end,cut,_ = env.step(action)
            cores.append(core)
            gates.append((1 if action==3 else 2) if waits else 0)
            aliases.append(len(waits))
            terminal.append(end)
            if end:
                assert r>0 and not cut
                break
        else:
            raise ValueError("Route did not reach goal")
    env.close()
    return np.array(starts),np.array(cores),np.array(gates),np.array(aliases),np.array(terminal)


def occupancy(table,p):
    starts,cores,gates,n,end = table
    mass = np.zeros(len(gates))
    mass[starts] = 1/len(starts)
    # Rows: early key, late key. Columns: number of equivalent waiting commands.
    weights=np.zeros((2,8))
    distinct=np.zeros_like(weights)
    total=unique_total=0.
    _,core_ids=np.unique(cores,axis=0,return_inverse=True)
    for t in range(H):
        active=mass>0
        total+=mass.sum()
        unique_total+=len(np.unique(core_ids[active]))
        for count in np.unique(n[gates==1]):
            mask=(gates==1)&(n==count)
            weights[int(t>=180),count]+=mass[mask].sum()
            distinct[int(t>=180),count]+=len(np.unique(core_ids[active&mask]))
        advance=mass*np.where(gates,p,1.)
        remaining=mass-advance
        remaining[1:]+=np.where(end,0.,advance)[:-1]
        mass=remaining
    return weights/total,distinct/unique_total


def settings(weights,c,p,kind):
    # concentration and conditional entropy decline relative to a uniform key wait
    base=np.ones(8)
    base[2:]=1/np.arange(2,8)
    def config(scales):
        cs=np.array([base+s*(c-base) for s in scales])
        loss=np.zeros_like(cs)
        n=np.arange(2,8)
        b=cs[:,2:]
        loss[:,2:]=(1-p)*(np.log(n)+b*np.log(b)+(1-b)*np.log((1-b)/(n-1)))
        return cs,loss
    a,b=(0.,0.),(1.,1.)
    full=config((1.,1.))[1]
    amounts=(weights*full).sum(axis=1)
    if kind=="matched":
        if np.any(amounts<=0) or np.any((weights>0)&(base>c)):
            raise ValueError("Infeasible entropy match")
        hi=int(np.argmax(amounts))
        small=amounts[1-hi]
        scales=[1.,1.]
        scales[hi]=brentq(lambda s:(weights[hi]*config((s,s))[1][hi]).sum()-small,0,1)
        a,b=(0.,scales[1]),(scales[0],0.)
    ca,la=config(a)
    cb,lb=config(b)
    return ca,cb,lb-la,amounts


def simulate(table,p,pool):
    starts,_,gates,n,end=table
    rng=generator(MASTER,30,pool)
    idx=rng.choice(starts,N)
    length=np.full(N,H)
    rewards=np.zeros(N)
    live=np.ones(N,bool)
    group=np.zeros((N,H),np.int8)
    count=np.zeros_like(group)
    buttons=rng.random((N,H))
    effect=np.zeros(N)
    for t in range(H):
        g=gates[idx]
        gated=live&(g!=0)
        wait=gated&(rng.random(N)>=p)
        effect+=wait*np.log1p(-p)+(gated&~wait)*np.log(p)
        group[wait&(g==1),t]=1+int(t>=180)
        group[wait&(g==2),t]=3
        count[gated,t]=n[idx[gated]]
        finish=live&end[idx]
        length[finish]=t+1
        rewards[finish]=1-.9*((t+1)/H)
        live &= ~finish
        idx+=live&~wait
    return rewards,length,group,count,buttons,effect


def score(sample,config,permute=False):
    rewards,length,group,n,u,effect=sample
    logs=np.zeros_like(u)
    for k in (1,2,3):
        mask=group==k
        count=n[mask]
        c=.999 if k==3 else config[k-1,count]
        major=u[mask]<c
        # Map both sampled alias and its probability under a cyclic renaming.
        command=np.where(major,0,1+np.floor((u[mask]-c)/(1-c)*(count-1)).astype(int))
        if permute:
            command=(command+1)%count
        logs[mask]=np.where(command==int(permute),np.log(c),np.log((1-c)/(count-1)))
    return (effect+logs.sum(axis=1))/length


def check_native(sample,config,expected,p,pool,layouts):
    """Re-execute fixed recordings and one success, if present, using the stock simulator."""
    rewards,length,group,n,buttons,_=sample
    initial=generator(MASTER,30,pool).choice(layouts,N)
    env=new_env()
    for i in np.unique(np.r_[0,1,np.flatnonzero(rewards>0)[:1]]).astype(int):
        objects=reset(env,int(initial[i]))
        logs=[]
        for t in range(length[i]):
            core=state(env,*objects)[:-1]
            action,waits=prescription(core)
            assert len(waits)==n[i,t]
            k=group[i,t]
            if k:
                assert k==(1+int(t>=180) if action==3 else 3)
                c=.999 if k==3 else config[k-1,len(waits)]
                u=buttons[i,t]
                j=0 if u<c else 1+int((u-c)/(1-c)*(len(waits)-1))
                action=waits[j]
                logs.append(np.log1p(-p)+np.log(c if j==0 else (1-c)/(len(waits)-1)))
            else:
                logs.append(np.log(p) if waits else 0.)
            _,r,end,cut,_=env.step(action)
            assert (end or cut)==(t+1==length[i])
        assert r==rewards[i]
        np.testing.assert_allclose(np.mean(logs),expected[i],atol=1e-12,rtol=0)
    env.close()


def run():
    assert (ROOT/"results/milestone_teacher/fresh_summary.json").is_file()
    OUT.mkdir(exist_ok=True)
    cfg=json.loads((ROOT/".validation/door_v4_original/source_v1_manifest.json").read_text())
    plan=json.loads((ROOT/"results/doorkey_bottleneck_planning/plans.json").read_text())
    layouts,paths=plan["layouts"],plan["shortest_paths"]
    best=np.mean([1-.9*(len(x)/H) for x in paths])
    default={pool:np.mean([evaluate(pool,i,l,s,"uniform") for i,(l,s) in enumerate(zip(layouts,paths))]) for pool in range(900,912)}
    table=transitions(cfg["bank"][1])
    rows=[]; cells=[]
    for rate_id,p in enumerate(RATES):
        weights,distinct=occupancy(table,p)
        for pool in range(900,912):
            sample=simulate(table,p,pool)
            rewards,length,group,n,_,_=sample
            f=np.column_stack([rewards>0,(rewards>0)*(1-length/H)])
            keys=sampling_keys(generator(MASTER,2,pool),N)
            # Gate state visits include both progress and wait. Distinguish key
            # from door on progress steps using mandatory key-before-door order.
            progress=(n>0)&(group==0)
            at_key=(n>0)&((np.cumsum(progress,axis=1)-progress)==0)
            per_episode=np.zeros_like(weights)
            for w,(lo,hi) in enumerate(((0,180),(180,H))):
                for count in np.unique(table[3][table[2]==1]):
                    visits=(at_key[:,lo:hi]&(n[:,lo:hi]==count)).sum(axis=1)
                    per_episode[w,count]=np.mean(visits/length)
            for c in CONCENTRATIONS:
                for kind in ("original","matched"):
                    ca,cb,d,amounts=settings(weights,c,p,kind)
                    residual=float(np.sum(weights*d))
                    if kind=="matched": assert abs(residual)<1e-9
                    row=dict(pool=pool,p=p,c=c,kind=kind,goals=int((rewards>0).sum()),entropy_A_minus_B=residual,
                             equal_episode_entropy_delta=float(np.sum(per_episode*d)),distinct_entropy_delta=float(np.sum(distinct*d)),
                             early_unadjusted_entropy_drop=amounts[0],late_unadjusted_entropy_drop=amounts[1],
                             matched_entropy_target=min(amounts) if kind=="matched" else "")
                    for split,config in [("A",ca),("B",cb)]:
                        for window in range(2):
                            for count in np.flatnonzero(weights[window]>0):
                                row[f"{split}_window{window}_aliases{count}"]=float(config[window,count])
                        scores=score(sample,config)
                        ids=paired(scores,LABELS,*keys)
                        if pool==900:
                            check_native(sample,config,scores,p,pool,cfg["bank"][1])
                            swapped=score(sample,config,True)
                            np.testing.assert_array_equal(swapped,scores)
                            np.testing.assert_array_equal(paired(swapped,LABELS,*keys),ids)
                        left,right=ids.T
                        y=np.sign(rewards[left]-rewards[right])
                        w=fit(f[left]-f[right],(1+y)/2)
                        modes={choice(w,len(path)) for path in paths}
                        assert modes==({"earliest"} if y.any() else {"uniform"})
                        row[split+"_strict"]=int(np.count_nonzero(y))
                        row[split+"_return"]=best if y.any() else default[pool]
                        npz(OUT/f"r{rate_id}_{pool}_{c}_{kind}_{split}.npz",ids=ids,scores=scores,utility=rewards,labels=y,weights=w)
                    row["gap"]=row["A_return"]-row["B_return"]
                    rows.append(row)
        for c in CONCENTRATIONS:
            for kind in ("original","matched"):
                rr=[r for r in rows if r["p"]==p and r["c"]==c and r["kind"]==kind]
                gap=interval([r["gap"] for r in rr])
                cells.append(dict(p=p,c=c,kind=kind,pools=len(rr),goals=sum(r["goals"] for r in rr),
                    A_revealing=sum(r["A_strict"]>0 for r in rr),B_revealing=sum(r["B_strict"]>0 for r in rr),
                    mean_gap=gap["mean"],lower95=gap["interval95"][0],upper95=gap["interval95"][1]))
        write_rows(OUT/"per_pool.csv",rows)
        write_rows(OUT/"cells.csv",cells)
        print("Completed progress probability",p,flush=True)


if __name__=="__main__":
    run()
