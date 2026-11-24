"""Collect two coupled native DoorKey trajectories and test on-policy acquisition."""
import argparse
import csv
import json
import importlib.metadata as metadata
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from scipy.stats import t

from diagnose_v1 import fresh_layouts, probe
from full_episode_completion import SEEDS, digest, sampling_keys
from h6_env import H, classes, feature_sum, new_env, reset, state
from h6_run import Net, fit, generator, modelprob, npz, readnp, savejson
from query_audit_v6 import paired
from repair_ppo import blocks


MASTER = 723810
N = 1024
SHARD = 32


def masses(p, effect):
    result = np.zeros_like(p)
    np.add.at(result, (np.arange(len(p))[:, None], effect), p)
    return result


def categorical(p, u):
    cdf = p.cumsum(axis=1)
    cdf[:, -1] = 1.
    return (u[:, None] >= cdf).sum(axis=1)


def policies(early, late, states):
    with torch.no_grad():
        pe, pb = modelprob(early, states), modelprob(late, states)
    effect = np.stack([classes(s) for s in states])
    physical = masses(pb, effect)
    pa = pe * np.take_along_axis(physical, effect, axis=1) / np.take_along_axis(masses(pe, effect), effect, axis=1)
    np.testing.assert_allclose(masses(pa, effect), physical, atol=1e-12, rtol=0)
    return pa, pb, physical, effect


def rollout_shard(early, late, layout_bank, rng):
    layouts = rng.choice(layout_bank, SHARD)
    envs = [(new_env(), new_env()) for _ in layouts]
    objs = [tuple(reset(e, layout) for e in pair) for pair, layout in zip(envs, layouts)]
    paths, actions, logs, diagnostics = [], [], [], []
    returns = np.zeros(SHARD)
    flags = np.zeros((SHARD,2), dtype=bool)
    for pair, objects in zip(envs, objs):
        initial = [state(e,*o) for e,o in zip(pair,objects)]
        assert initial[0] == initial[1]
        paths.append([initial[0]])
        actions.append([])
        logs.append([])
        diagnostics.append([])
    live = np.arange(SHARD)
    while len(live):
        pa,pb,physical,effect = policies(early,late,[paths[i][-1] for i in live])
        ix = np.arange(len(live))
        picked = categorical(physical,rng.random(len(live)))
        active = effect == picked[:,None]
        denominator = physical[ix,picked,None]
        u = rng.random(len(live))
        a = categorical(pa*active/denominator,u)
        b = categorical(pb*active/denominator,u)
        assert np.array_equal(effect[ix,a],picked) and np.array_equal(effect[ix,b],picked)
        scores = np.log(np.stack([pa[ix,a],pb[ix,b],physical[ix,picked]],axis=1))
        tv = np.abs(pa-pb).sum(axis=1)/2
        entropy_delta = (pa*np.log(pa)-pb*np.log(pb)).sum(axis=1)
        next_live = []
        for j,i in enumerate(live):
            # Both commands actually execute in separate simulator instances.
            ea,eb = envs[i]
            _,r,end,cut,_ = ea.step(int(a[j]))
            _,rb,endb,cutb,_ = eb.step(int(b[j]))
            sa,sb = state(ea,*objs[i][0]),state(eb,*objs[i][1])
            assert sa == sb and (r,end,cut) == (rb,endb,cutb)
            paths[i].append(sa)
            actions[i].append((a[j],b[j]))
            logs[i].append(scores[j])
            diagnostics[i].append((tv[j],entropy_delta[j]))
            returns[i] += r
            flags[i] = (end,cut)
            if not (end or cut):
                next_live.append(i)
        live = np.array(next_live,dtype=int)
    for pair in envs:
        for e in pair:
            e.close()
    length = np.array(list(map(len,actions)))
    assert (length[returns==0]==H).all() and np.array_equal(flags[:,0],returns>0)
    return dict(states=np.concatenate(paths).astype(np.int16), actions=np.concatenate(actions).astype(np.int8),
                logp=np.concatenate(logs), diagnostic=np.concatenate(diagnostics), length=length,
                utility=returns, flags=flags, layout=layouts, phi=np.stack([feature_sum(s) for s in paths]))


def collect(job):
    seed,rep,checkpoint,folder,layouts = job
    torch.set_num_threads(1)
    nets = []
    for q in (2,4):
        net = Net()
        net.load_state_dict(torch.load(checkpoint/f"seed_{seed}"/f"ppo_{q}.pt",map_location="cpu",weights_only=True)["model"])
        nets.append(net.eval())
    folder.mkdir(exist_ok=True,parents=True)
    feats, utility, scores = [], [], []
    count = different = 0
    diag = np.zeros(2)
    for start in range(0,N,SHARD):
        path = folder/f"rollout_{start:04}.npz"
        if not path.exists():
            data = rollout_shard(*nets, layouts, generator(MASTER,1,seed,rep,start))
            npz(path,**data)
        else:
            data = readnp(path)
        lens = data["length"]
        idx = np.r_[0,np.cumsum(lens)[:-1]]
        scores.extend(np.add.reduceat(data["logp"],idx,axis=0)/lens[:,None])
        feats.extend(data["phi"])
        utility.extend(data["utility"])
        count += lens.sum()
        different += np.count_nonzero(data["actions"][:,0] != data["actions"][:,1])
        diag += data["diagnostic"].sum(axis=0)
    npz(folder/"pool.npz",phi=feats,utility=utility,score=scores)
    savejson(folder/"drift.json",dict(steps=int(count),command_changes=int(different),
        mean_tv=float(diag[0]/count),mean_entropy_B_minus_A=float(diag[1]/count),
        successes=int(np.count_nonzero(utility)),paired_transition_mismatches=0))
    print("Collected",seed,rep,flush=True)


def queries(folder,seed,pool,draw):
    data = readnp(folder/"pool.npz")
    scores,F,R = data["score"],data["phi"],data["utility"]
    rng = generator(MASTER,2,seed,pool,draw)
    common = paired(None,96,*sampling_keys(rng,N))
    rest = np.setdiff1d(np.arange(N),common)
    keys = sampling_keys(rng,len(rest))
    scale = np.maximum(F.std(0),1)
    for i,arm in enumerate("AB"):
        ids = np.vstack([common, rest[paired(scores[rest,i],32,*keys)]])
        assert len(np.unique(ids)) == 256
        l,r = ids.T
        y = (1+np.sign(R[l]-R[r]))/2
        w = fit((F[l]-F[r])/scale,y)/scale
        dest = folder/f"draw_{draw}"/arm
        dest.mkdir(parents=True,exist_ok=True)
        npz(dest/"training.npz",ids=ids,y=y,w=w)


def train(job):
    seed,pool,draw,repeat,arm,folder,train_layouts,eval_layouts = job
    torch.set_num_threads(1)
    dest = folder/f"draw_{draw}"/arm
    path = dest/f"ppo_{repeat}"
    path.mkdir(exist_ok=True)
    evaluated = path/"eval.npz"
    if not evaluated.exists():
        w = readnp(dest/"training.npz")["w"]
        @lru_cache(maxsize=40000)
        def reward(s,ns):
            return float(feature_sum([s,ns]) @ w)
        trainseed = int(generator(MASTER,3,seed,pool,draw,repeat).integers(2**30))
        evalseed = int(generator(MASTER,4,seed,pool,draw,repeat).integers(2**30))
        net = blocks(trainseed,train_layouts,path,False,range(4),reward=reward)
        vals = probe(net,evalseed,eval_layouts,1)
        npz(evaluated,returns=vals,layouts=eval_layouts)
    ret = readnp(evaluated)["returns"]
    assert ret.shape == (100,) and np.all((ret>=0)&(ret<=1))
    return dict(seed=seed,pool=pool,draw=draw,repeat=repeat,arm=arm,
                native_return=float(ret.mean()),success=float((ret>0).mean()))


def summarize(rows):
    lookup = {(r["seed"],r["pool"],r["draw"],r["repeat"],r["arm"]):r["native_return"] for r in rows}
    assert len(lookup)==48
    by_pool = np.array([[np.mean([lookup[s,p,d,k,"A"]-lookup[s,p,d,k,"B"]
                    for d in range(2) for k in range(2)]) for p in range(2)] for s in SEEDS])
    variance = by_pool.var(axis=1,ddof=1)/2/9
    mean = by_pool.mean()
    df = variance.sum()**2 / (variance@variance) if variance.sum() else 3.
    radius = t.ppf(.975,df)*np.sqrt(variance.sum())
    return dict(primary="A minus B native return",pool_differences=by_pool.tolist(),seeds=SEEDS,
        mean=float(mean),interval=[float(mean-radius),float(mean+radius)],df=float(df),
        family_means=by_pool.mean(axis=1).tolist(),
        supportive=bool(mean>=.02 and mean-radius>0 and (by_pool.mean(axis=1)>0).all()))


def run(manifest, checkpoints, out, workers):
    config = json.loads(manifest.read_text())
    assert config["seeds"]==SEEDS and not config["smoke"]
    root = Path(__file__).parent
    protocol = root.parent/"ON_POLICY_DOORKEY_PROTOCOL.md"
    design = dict(master=MASTER,episodes=N,protocol=digest(protocol),manifest=digest(manifest),
        checkpoints={f"{s}_{q}":digest(checkpoints/f"seed_{s}"/f"ppo_{q}.pt") for s in SEEDS for q in (2,4)},
        code={n:digest(root/n) for n in ("on_policy_doorkey.py","full_episode_completion.py","h6_env.py",
            "h6_run.py","repair_ppo.py","query_audit_v6.py","diagnose_v1.py")},
        versions={p:metadata.version(p) for p in config["versions"]})
    out.mkdir(exist_ok=True,parents=True)
    path = out/"design.json"
    if path.exists() and json.loads(path.read_text())!=design:
        raise ValueError("Existing files belong to a different design")
    savejson(path,design)
    fresh = fresh_layouts(config["bank"],192)
    shuffled = generator(MASTER,0).permutation(fresh).tolist()
    replay,eval_layouts = shuffled[:92],shuffled[92:]
    savejson(out/"layouts.json",dict(replay=replay,evaluation=eval_layouts))
    collect_jobs,train_jobs = [],[]
    for s in SEEDS:
        for p in range(2):
            folder = out/f"seed_{s}"/f"pool_{p}"
            collect_jobs.append((s,p,checkpoints,folder,replay))
            for d in range(2):
                for k in range(2):
                    for a in "AB":
                        train_jobs.append((s,p,d,k,a,folder,config["bank"][0],eval_layouts))
    with ProcessPoolExecutor(max_workers=workers) as executor:
        list(executor.map(collect,collect_jobs))
        for s,p,_,folder,_ in collect_jobs:
            for draw in range(2):
                queries(folder,s,p,draw)
        rows=list(executor.map(train,train_jobs))
    with (out/"runs.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    result=summarize(rows)
    savejson(out/"summary.json",result)
    print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("manifest","checkpoints","out"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--workers",type=int,default=2)
    args=parser.parse_args()
    run(args.manifest,args.checkpoints,args.out,args.workers)
