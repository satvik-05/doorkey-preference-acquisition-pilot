"""Run the frozen teacher comparison on archived and independent DoorKey pools."""
import json
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from bottleneck_learning import write_rows
from bottleneck_planning import EPISODES, H, LABELS, MASTER, evaluate, next_core, records
from full_episode_completion import sampling_keys
from h6_env import new_env, reset, state
from h6_run import fit, generator, npz, readnp, savejson
from matched_native_baseline import interval
from query_audit_v6 import paired

ROOT = Path(__file__).resolve().parents[1]
HIST = ROOT / "results/doorkey_bottleneck_planning"
OUT = ROOT / "results/milestone_teacher"
MODES = ("neither", "key", "unlocked", "earliest", "latest")


def milestone_paths(start):
    queue = deque([(start, ())])
    seen = {start}
    found = {}
    while queue and len(found) < 2:
        core, path = queue.popleft()
        for i, reached in enumerate((core[9], not core[6])):
            if reached and i not in found:
                found[i] = path
        for act in range(7):
            nxt = next_core(core, act)
            if nxt not in seen:
                seen.add(nxt)
                queue.append((nxt, path + (act,)))
    return found[0], found[1]


def candidates(layout, shortest):
    env = new_env()
    obj = reset(env, layout)
    key, door = milestone_paths(state(env, *obj)[:-1])
    wait = [6] * H
    plans = [wait, list(key)+wait, list(door)+wait, shortest, wait[:H-len(shortest)]+shortest]
    fs, returns = [], []
    for mode, plan in zip(MODES, plans):
        obj = reset(env, layout)
        picked = unlocked = False
        for t, a in enumerate(plan, 1):
            _, r, end, cut, _ = env.step(a)
            s = state(env, *obj)
            picked |= bool(s[9])
            unlocked |= not s[6]
            if end or cut:
                break
        assert (end or cut) and (end == (mode in ("earliest","latest")))
        assert picked == (mode != "neither") and unlocked == (mode not in ("neither","key"))
        fs.append([picked, unlocked, end, end*(1-t/H)])
        returns.append(r)
    env.close()
    return fs, returns


def study(job):
    pool, replay, layouts, plans, cf, cr = job
    folder = OUT / f"pool_{pool}"
    folder.mkdir(exist_ok=True)
    source = HIST / folder.name if pool < 800 else folder
    # records reads and validates existing shards, generating only missing fresh shards.
    if pool < 800:
        assert len(list(source.glob("shard_*.npz"))) == 32
    rewards, terminal, scores, _ = records(pool, replay, source)
    keys = sampling_keys(generator(MASTER,2,pool),EPISODES)
    queries = {arm:paired(scores[:,i], LABELS, *keys) for i,arm in enumerate("AB")}
    for arm, ids in queries.items():
        if pool < 800:
            np.testing.assert_array_equal(ids,readnp(source/f"{arm}.npz")["ids"])
    npz(folder/"fixed_queries.npz", **queries)
    milestones = []
    for shard in sorted(source.glob("shard_*.npz")):
        data = readnp(shard)
        offset = 0
        for length in data["length"]:
            path = data["s"][offset:offset+length+1]
            milestones.append([path[:,9].any(), (path[:,6]==0).any()])
            offset += length+1
    features = np.column_stack([milestones,terminal])
    tier = np.asarray(milestones,dtype=int).sum(axis=1)
    assert features.shape == (EPISODES,4)
    assert np.all(features[:,0] >= features[:,1]) and np.all(features[:,1] >= features[:,2])
    milestone = np.where(rewards>0,3+rewards,tier)
    uniform = None
    rows = []
    for arm, ids in queries.items():
        left,right = ids.T
        native_sign = np.sign(rewards[left]-rewards[right])
        new_sign = np.sign(milestone[left]-milestone[right])
        np.testing.assert_array_equal(new_sign[native_sign!=0],native_sign[native_sign!=0])
        row = dict(pool=pool,arm=arm,goals=int(np.count_nonzero(rewards)))
        for lo,hi in [(0,1),(0,2),(1,2)]:
            match = (np.minimum(tier[left],tier[right])==lo)&(np.maximum(tier[left],tier[right])==hi)
            row[f"new_{lo}_{hi}"] = int(np.sum(match & (native_sign==0) & (new_sign!=0)))
        assert sum(row[k] for k in ("new_0_1","new_0_2","new_1_2")) == np.count_nonzero(new_sign)-np.count_nonzero(native_sign)
        success_door = ((rewards[left]>0)&(rewards[right]==0)&(tier[right]==2))
        success_door |= ((rewards[right]>0)&(rewards[left]==0)&(tier[left]==2))
        row["success_vs_door_timeout"] = int(success_door.sum())
        for teacher,signs in [("native",native_sign),("milestone",new_sign)]:
            w = fit(features[left]-features[right],(1+signs)/2)
            if np.all(w==0):
                if uniform is None:
                    uniform = [evaluate(pool,i,layout,plan,"uniform") for i,(layout,plan) in enumerate(zip(layouts,plans))]
                vals = uniform
                modes = ["uniform"]*len(layouts)
            else:
                values = cf @ w
                idx = np.argmax(values >= (values.max(axis=1,keepdims=True)-1e-10),axis=1)
                vals = cr[np.arange(len(idx)),idx]
                modes = [MODES[i] for i in idx]
            row[teacher+"_return"] = float(np.mean(vals))
            row[teacher+"_strict"] = int(np.count_nonzero(signs))
            for name in (*MODES,"uniform"):
                row[teacher+"_"+name] = modes.count(name)
            npz(folder/f"{arm}_{teacher}.npz",ids=ids,weights=w,signs=signs,returns=vals,modes=modes)
        rows.append(row)
    print("Completed pool",pool,flush=True)
    return rows


if __name__ == "__main__":
    assert (ROOT/"results/matched_native_baseline/summary.json").is_file(), "Finish native PPO first"
    OUT.mkdir(exist_ok=True)
    cfg=json.loads((ROOT/".validation/door_v4_original/source_v1_manifest.json").read_text())
    bank=json.loads((HIST/"plans.json").read_text())
    layouts,plans=bank["layouts"],bank["shortest_paths"]
    assert layouts==cfg["bank"][5]
    cf,cr=map(np.array,zip(*(candidates(l,p) for l,p in zip(layouts,plans))))
    for name,pools in [("exploratory",range(700,712)),("fresh",range(800,824))]:
        with ProcessPoolExecutor(4) as ex:
            batches=list(ex.map(study,[(i,cfg["bank"][1],layouts,plans,cf,cr) for i in pools]))
        write_rows(OUT/f"{name}.csv",[r for batch in batches for r in batch])
        summary={}
        gaps={}
        for teacher in ("native","milestone"):
            gaps[teacher]=np.array([a[teacher+"_return"]-b[teacher+"_return"] for a,b in batches])
            summary[teacher+"_gap"]=interval(gaps[teacher])
            for ix,arm in enumerate("AB"):
                summary[teacher+"_"+arm]=float(np.mean([batch[ix][teacher+"_return"] for batch in batches]))
        summary["change_in_gap"]=interval(gaps["milestone"]-gaps["native"])
        savejson(OUT/f"{name}_summary.json",summary)
        print(name,summary,flush=True)
