"""On-policy paired native DoorKey rollouts for the locked bottleneck stress test."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from math import log, log1p
from pathlib import Path

import numpy as np

from full_episode_completion import digest
from h6_env import H, classes, feature_sum, new_env, reset, route, state
from h6_run import generator, npz, readnp, savejson


MASTER = 1147931
POOLS = 16
EPISODES = 1024
SHARD = 32
ATTEMPT = 1 / 4096
CONCENTRATED = .999


@lru_cache(maxsize=12000)
def prescription(core):
    """The only policy intervention occurs while waiting to pick up the key."""
    action = route(core)
    gate = action == 3 or (action == 5 and bool(core[6]))
    if not gate:
        return action, ()
    effect = classes((*core, 0))
    other_waits = tuple(int(i) for i in np.flatnonzero(effect[:6] == effect[6]))
    assert other_waits and effect[action] != effect[6]
    return action, (6, *other_waits)


@lru_cache(maxsize=8)
def waiting_logs(n):
    physical = log1p(-ATTEMPT)
    return (physical-log(n), physical+log(CONCENTRATED),
            physical+log((1-CONCENTRATED)/(n-1)), physical)


def commands(core, effect_key, button_key):
    action, waits = prescription(core)
    if not waits:
        return action, action, (0., 0., 0.)
    if effect_key < ATTEMPT:
        return action, action, (log(ATTEMPT),) * 3
    n = len(waits)
    uniform, major, minor, effect = waiting_logs(n)
    if button_key < CONCENTRATED:
        b, log_b = 6, major
    else:
        index = min(n-2, int((button_key-CONCENTRATED)/(1-CONCENTRATED)*(n-1)))
        b, log_b = waits[1+index], minor
    if action == 3:
        return waits[int(button_key*n)], b, (uniform, log_b, effect)
    return b, b, (log_b, log_b, effect)


def episode(envs, layout, keys):
    ea, eb = envs
    da, db = reset(ea,layout), reset(eb,layout)
    s = state(ea,*da)
    assert s == state(eb,*db)
    path, actions, logs = [s], [], []
    total = 0.
    for u,v in keys:
        a,b,score = commands(s[:-1],u,v)
        _,r,end,cut,_ = ea.step(a)
        _,rb,endb,cutb,_ = eb.step(b)
        s = state(ea,*da)
        assert s == state(eb,*db) and (r,end,cut) == (rb,endb,cutb)
        path.append(s)
        actions.append((a,b))
        logs.append(score)
        total += r
        if end or cut:
            break
    assert end or cut
    assert (total>0) == end and (total>0 or len(actions)==H)
    return path,actions,logs,total,(end,cut)


def collect_pool(job):
    pool,bank,folder = job
    folder.mkdir(exist_ok=True,parents=True)
    envs = (new_env(), new_env())
    scores, features, utilities, lengths, phases = [], [], [], [], []
    mismatched_commands = 0
    for start in range(0,EPISODES,SHARD):
        shard = folder/f"replay_{start:04}.npz"
        if not shard.exists():
            states,actions,logs,returns,flags,layouts = [],[],[],[],[],[]
            for index in range(start,start+SHARD):
                rng = generator(MASTER,1,pool,index)
                layout = int(rng.choice(bank))
                path,act,lp,r,flag = episode(envs,layout,rng.random((H,2)))
                states.append(np.asarray(path,dtype=np.int16))
                actions.append(np.asarray(act,dtype=np.int8))
                logs.append(np.asarray(lp))
                returns.append(r)
                flags.append(flag)
                layouts.append(layout)
            npz(shard,s=np.concatenate(states),a=np.concatenate(actions),logs=np.concatenate(logs),
                utility=returns,flags=flags,layout=layouts,length=[len(a) for a in actions])
        d = readnp(shard)
        si=ai=0
        for size,r in zip(d["length"],d["utility"]):
            path = d["s"][si:si+size+1]
            scores.append(d["logs"][ai:ai+size].mean(axis=0))
            features.append(feature_sum(path))
            phases.append((np.any(path[:,9]),np.any(path[:,6]==0)))
            utilities.append(r)
            lengths.append(size)
            si+=size+1
            ai+=size
        assert si==len(d["s"]) and ai==len(d["a"])==len(d["logs"])
        mismatched_commands+=int(np.count_nonzero(d["a"][:,0]!=d["a"][:,1]))
    for env in envs:
        env.close()
    npz(folder/"pool.npz",score=scores,phi=features,utility=utilities,length=lengths,phases=phases)
    stats=dict(pool=pool,episodes=len(lengths),steps=int(sum(lengths)),command_changes=mismatched_commands,
               picked_key=int(np.sum(np.array(phases)[:,0])),unlocked=int(np.sum(np.array(phases)[:,1])),
               successes=int(np.count_nonzero(utilities)),transition_mismatches=0)
    savejson(folder/"collection.json",stats)
    print("Completed paired rollout pool", pool, flush=True)
    return stats


def run(manifest,out,workers):
    cfg=json.loads(manifest.read_text())
    assert cfg["episodes"]==EPISODES and not cfg["smoke"]
    root=Path(__file__).parent
    design=dict(master=MASTER,pools=POOLS,n=EPISODES,attempt=ATTEMPT,concentration=CONCENTRATED,
                protocol=digest(root.parent/"DOORKEY_BOTTLENECK_PROTOCOL.md"),manifest=digest(manifest),
                sources={s:digest(root/s) for s in ("bottleneck_rollouts.py","h6_env.py","h6_run.py")})
    out.mkdir(exist_ok=True,parents=True)
    mark=out/"collection_design.json"
    if mark.exists() and json.loads(mark.read_text())!=design:
        raise ValueError("Source or design changed; use a separate output directory")
    savejson(mark,design)
    jobs=[(i,cfg["bank"][1],out/f"pool_{i:02}") for i in range(POOLS)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows=list(ex.map(collect_pool,jobs))
    savejson(out/"collection.json",rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--workers",type=int,default=2)
    args=parser.parse_args()
    run(args.manifest,args.out,args.workers)
