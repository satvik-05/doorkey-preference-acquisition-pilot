"""Independent multi-step planning control with a fitted terminal reward."""
import argparse
import copy
import json
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from bottleneck_learning import ARMS, LABELS, paired_summary, restore_one, write_rows
from bottleneck_rollouts import MASTER, EPISODES, episode
from full_episode_completion import digest, sampling_keys
from h6_env import DIR, GOAL, H, cell, classes, new_env, reset, route, state
from h6_run import fit, generator, npz, readnp, savejson
from query_audit_v6 import paired


POOL_IDS = range(700, 712)
CHUNK = 32


@lru_cache(maxsize=100000)
def next_core(core, action):
    x,y,o,dx,dy,opened,locked,kx,ky,carried=core
    vx,vy=DIR[o]
    nx,ny=x+vx,y+vy
    ahead=cell(nx,ny,(*core,0))
    if action==0:
        o=(o-1)%4
    elif action==1:
        o=(o+1)%4
    elif action==2 and ahead in ("empty","open","goal"):
        x,y=nx,ny
    elif action==3 and ahead=="key" and not carried:
        kx,ky,carried=-1,-1,1
    elif action==4 and carried and ahead=="empty":
        kx,ky,carried=nx,ny,0
    elif action==5 and ahead in ("door","open") and (not locked or carried):
        opened,locked=1-opened,0
    return x,y,o,dx,dy,opened,locked,kx,ky,carried


def shortest_plan(initial):
    queue=deque([initial])
    parent={initial:None}
    while queue:
        current=queue.popleft()
        if current[:2]==GOAL:
            path=[]
            while parent[current] is not None:
                current,action=parent[current]
                path.append(action)
            return path[::-1]
        for action in range(7):
            nxt=next_core(current,action)
            if nxt not in parent:
                parent[nxt]=current,action
                queue.append(nxt)
    raise RuntimeError("No path to goal")


def plan_bank(layouts):
    """Check the dynamics model against native MiniGrid on every plan prefix."""
    plans=[]
    env=new_env()
    for layout in layouts:
        obj=reset(env,layout)
        plan=shortest_plan(state(env,*obj)[:-1])
        assert 0<len(plan)<H
        for i,action in enumerate(plan):
            core=state(env,*obj)[:-1]
            for candidate in range(7):
                clone,objects=copy.deepcopy((env,obj))
                _,_,end,_,_=clone.step(candidate)
                model=next_core(core,candidate)
                assert state(clone,*objects)[:-1]==model and bool(end)==(model[:2]==GOAL)
                clone.close()
            _,_,end,cut,_=env.step(action)
            assert not cut and end==(i==len(plan)-1)
        plans.append(plan)
    env.close()
    return plans


def check_native(shard, pos):
    """Replay both logged streams with normal observation generation."""
    i=sum(shard["length"][:pos])
    si=i+pos
    size=shard["length"][pos]
    for j in range(2):
        env=new_env()
        obj=reset(env,int(shard["layout"][pos]))
        total=0.
        for k,ac in enumerate(shard["a"][i:i+size,j],1):
            _,r,end,cut,_=env.step(int(ac))
            assert tuple(shard["s"][si+k])==state(env,*obj)
            assert (end or cut)==(k==size)
            total+=r
        assert total==shard["utility"][pos]
        env.close()


@lru_cache(maxsize=15000)
def effect_mass(core, command):
    ideal=route(core)
    if ideal!=3 and not (ideal==5 and core[6]):
        assert command==ideal
        return 1.
    if command==ideal:
        return 1/4096
    groups=classes((*core,0))
    assert groups[command]==groups[6]
    return 4095/4096


def records(pool,bank,folder):
    """Keep full logs, collect all sampled episodes, and check effect likelihoods."""
    envs=new_env(),new_env()
    for env in envs:
        # Native step/reset generate a pixel crop that neither policy reads.
        env.gen_obs=dict
    R,F,S=[],[],[]
    checked=0
    for start in range(0,EPISODES,CHUNK):
        shard_path=folder/f"shard_{start:04}.npz"
        if not shard_path.exists():
            paths,commands,logs,lengths,returns,layouts=[],[],[],[],[],[]
            for i in range(start,start+CHUNK):
                rng=generator(MASTER,1,pool,i)
                layout=int(rng.choice(bank))
                path,actions,log,r,_=episode(envs,layout,rng.random((H,2)))
                paths.append(np.asarray(path,np.int16))
                commands.append(np.asarray(actions,np.int8))
                logs.append(np.asarray(log))
                lengths.append(len(actions))
                returns.append(r)
                layouts.append(layout)
            npz(shard_path,s=np.concatenate(paths),a=np.concatenate(commands),logp=np.concatenate(logs),
                length=lengths,utility=returns,layout=layouts)
        z=readnp(shard_path)
        # Fixed sample from every shard plus every success, using a stock simulator.
        for idx in np.union1d([0],np.flatnonzero(z["utility"]>0)):
            check_native(z,int(idx))
            checked+=2
        si=ai=0
        for j,size in enumerate(z["length"]):
            path=z["s"][si:si+size+1]
            action=z["a"][ai:ai+size]
            lp=z["logp"][ai:ai+size]
            # A waiting step can repeat many times. Recompute masses once per
            # distinct pre-action state and command within the episode.
            fields=np.column_stack([path[:-1,:-1],action])
            unique,indices=np.unique(fields,axis=0,return_inverse=True)
            lookup=np.array([[effect_mass(tuple(row[:-2]),int(ac)) for ac in row[-2:]] for row in unique])
            mlog=np.log(lookup[indices.ravel()])
            np.testing.assert_allclose(mlog[:,0],mlog[:,1],rtol=0,atol=0)
            np.testing.assert_allclose(mlog[:,0],lp[:,2],rtol=0,atol=1e-14)
            goal=tuple(path[-1,:2])==GOAL
            F.append((float(goal),goal*(1-size/H)))
            R.append(z["utility"][j])
            assert (R[-1]>0)==goal
            S.append([*lp[:,:2].mean(axis=0),*mlog.mean(axis=0)])
            ai+=size
            si+=size+1
        assert ai==len(z["a"]) and si==len(z["s"])
    for env in envs:
        env.close()
    return np.array(R),np.array(F),np.array(S),checked


def choice(w,length):
    if np.all(w==0):
        return "uniform"
    earliest=w[0]+w[1]*(1-length/H)
    latest=w[0]
    if max(earliest,latest)<=0:
        return "timeout"
    return "earliest" if earliest>=latest else "latest"


def evaluate(pool,layout_index,layout,plan,mode):
    env=new_env()
    reset(env,layout)
    rng=generator(MASTER,9,pool,layout_index)
    wait=H-len(plan) if mode=="latest" else 0
    total=0.
    for step in range(H):
        if mode=="uniform":
            command=int(rng.integers(7))
        elif mode=="timeout" or step<wait:
            command=6
        else:
            command=plan[step-wait]
        _,r,end,cut,_=env.step(command)
        total+=r
        if end or cut:
            break
    env.close()
    if mode in ("earliest","latest"):
        assert end and step+1==len(plan)+wait
    return total


def study_pool(job):
    pool,repbank,evbank,plans,root=job
    folder=root/f"pool_{pool}"
    folder.mkdir(exist_ok=True,parents=True)
    R,F,S,checked=records(pool,repbank,folder)
    keys=sampling_keys(generator(MASTER,2,pool),EPISODES)
    sets={arm:paired(score,LABELS,*keys) for arm,score in zip(ARMS,(S[:,0],S[:,1],S[:,2],None))}
    np.testing.assert_array_equal(sets["effect"],paired(S[:,3],LABELS,*keys))
    extra,status=restore_one(sets["A"],sets["B"],R,generator(MASTER,3,pool))
    sets.update(extra)
    # Reuse a native evaluation only for the same pool, layout, action plan and random seed.
    cache={}
    rows=[]
    for arm,ids in sets.items():
        assert np.unique(ids).size==2*LABELS
        left,right=ids.T
        wins=np.sign(R[left]-R[right])
        row=dict(pool=pool,arm=arm,successes=int((R>0).sum()),checked_native_episodes=checked,
                 success_timeout=int(np.sum((R[left]>0)!=(R[right]>0))),rescue_status=status)
        saved=dict(ids=ids,labels=(1+wins)/2,layouts=evbank)
        signed=[]
        for world,label in [(1,"native"),(-1,"reversed")]:
            w=fit(F[left]-F[right],(1+world*wins)/2)
            values=[]
            for j,(layout,plan) in enumerate(zip(evbank,plans)):
                mode=choice(w,len(plan))
                if (j,mode) not in cache:
                    cache[j,mode]=evaluate(pool,j,layout,plan,mode)
                values.append(cache[j,mode])
            signed.append(float(world*np.mean(values)))
            row[f"{label}_return"]=signed[-1]
            saved[f"{label}_weights"]=w
            saved[f"{label}_physical_returns"]=values
        row["symmetric_return"]=float(np.mean(signed))
        npz(folder/f"{arm}.npz",**saved)
        rows.append(row)
    print("Completed planning control",pool,flush=True)
    return rows


def run(manifest,out,workers):
    cfg=json.loads(manifest.read_text())
    root=Path(__file__).parent
    design=dict(pools=list(POOL_IDS),manifest=digest(manifest),protocol=digest(root.parent/"DOORKEY_PLANNING_CONTROL_PROTOCOL.md"),
                sources={n:digest(root/n) for n in ("bottleneck_planning.py","bottleneck_learning.py","bottleneck_rollouts.py",
                        "h6_env.py","h6_run.py","query_audit_v6.py")})
    out.mkdir(exist_ok=True,parents=True)
    mark=out/"design.json"
    if mark.exists() and json.loads(mark.read_text())!=design:
        raise ValueError("Existing planning-control design differs")
    savejson(mark,design)
    replay,evbank=cfg["bank"][1],cfg["bank"][5]
    assert set(replay).isdisjoint(evbank) and set(cfg["bank"][4]).isdisjoint(evbank)
    plans=plan_bank(evbank)
    assert len(plans)==100
    savejson(out/"plans.json",dict(layouts=evbank,shortest_paths=plans))
    jobs=[(i,replay,evbank,plans,out) for i in POOL_IDS]
    if workers==1:
        rows=[r for job in jobs for r in study_pool(job)]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            rows=[r for batch in ex.map(study_pool,jobs) for r in batch]
    write_rows(out/"per_arm.csv",rows)
    lookup={(r["pool"],r["arm"]):r for r in rows}
    def delta(a,b,metric):
        return [lookup[i,a][metric]-lookup[i,b][metric] for i in POOL_IDS if (i,a) in lookup and (i,b) in lookup]
    report=dict(native_A_minus_B=paired_summary(delta("A","B","native_return")),
                balanced_A_minus_B=paired_summary(delta("A","B","symmetric_return")),
                native_uniform_minus_B=paired_summary(delta("uniform","B","native_return")),
                native_restored_minus_sham=paired_summary(delta("restored","sham","native_return")),
                mean_extra_goal_labels=float(np.mean(delta("A","B","success_timeout"))))
    primary=report["native_A_minus_B"]
    report["supports_planner_harm"]=bool(primary["mean"]>=.02 and primary["interval95"][0]>0 and report["mean_extra_goal_labels"]>0)
    savejson(out/"summary.json",report)
    print(json.dumps(report,indent=2),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("manifest",type=Path)
    ap.add_argument("out",type=Path)
    ap.add_argument("--workers",type=int,default=1)
    args=ap.parse_args()
    run(args.manifest,args.out,args.workers)
