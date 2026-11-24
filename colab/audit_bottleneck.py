"""Independent command probability, episode, query and return checks for the stress test."""
import csv
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

from bottleneck_learning import ARMS, LABELS, REPEATS, summarize, weight_id, write_rows
from bottleneck_rollouts import EPISODES, MASTER, POOLS
from full_episode_completion import sampling_keys
from h6_env import H, check_classes, classes, feature_sum, new_env, reset, route, state
from h6_run import generator, readnp, savejson
from query_audit_v6 import paired


@lru_cache(maxsize=16000)
def probability_tables(core):
    """Build complete probability vectors directly from the written design."""
    effects = classes((*core,0))
    ideal = route(core)
    p = np.zeros((2,7))
    gate = ideal == 3 or (ideal == 5 and bool(core[6]))
    if gate:
        hold = effects==effects[6]
        others = hold.copy()
        others[6] = False
        assert effects[ideal] != effects[6] and np.count_nonzero(others)>0
        p[:,ideal] = 1/4096
        wait = 4095/4096
        p[:,others] = wait*.001/np.count_nonzero(others)
        p[:,6] = wait*.999
        if ideal == 3:
            p[0,hold] = wait/np.count_nonzero(hold)
    else:
        p[:,ideal] = 1
    m = np.stack([np.bincount(effects,weights=row,minlength=7) for row in p])
    np.testing.assert_allclose(p.sum(axis=1),1.)
    np.testing.assert_allclose(m[0],m[1],rtol=0,atol=1e-14)
    # The stored physical score is associated with the effect of the logged command.
    return p[0],p[1],m[0,effects],m[1,effects],effects


def verify_native(shard):
    """Replay both full streams of the first logged episode in each shard."""
    for arm in range(2):
        env = new_env()
        obj = reset(env,int(shard["layout"][0]))
        np.testing.assert_array_equal(state(env,*obj),shard["s"][0])
        total = 0.
        gate_checked = False
        size = shard["length"][0]
        for i,command in enumerate(shard["a"][:size,arm]):
            if not gate_checked and route(tuple(shard["s"][i,:-1])) in (3,5):
                check_classes(env,*obj)
                gate_checked=True
            _,r,end,cut,_=env.step(int(command))
            total += r
            np.testing.assert_array_equal(state(env,*obj),shard["s"][i+1])
            assert (end or cut)==(i+1==size)
        assert total == shard["utility"][0] and (end,cut)==tuple(shard["flags"][0])
        env.close()


def check_replay(pool, folder):
    data = readnp(folder/"pool.npz")
    samples, checked_steps, max_error = 0,0,0.
    class_scores = []
    for path in sorted(folder.glob("replay_*.npz")):
        z=readnp(path)
        assert int(path.stem.split("_")[1]) == samples
        length=z["length"]
        n=len(length)
        # Compare the two class likelihoods from independently normalized A/B vectors.
        before=np.delete(z["s"],np.cumsum(length+1)-1,axis=0)
        cores, lookup = np.unique(before[:,:-1],axis=0,return_inverse=True)
        lookup=lookup.ravel()
        p_a,p_b,m_a,m_b,effects=np.stack([probability_tables(tuple(s)) for s in cores],axis=1)
        a,b=z["a"].T
        np.testing.assert_array_equal(effects[lookup,a],effects[lookup,b])
        logs=np.log(np.column_stack([p_a[lookup,a],p_b[lookup,b],m_a[lookup,a]]))
        second_class=np.log(m_b[lookup,b])
        np.testing.assert_allclose(logs[:,2],second_class,atol=1e-14,rtol=0)
        np.testing.assert_allclose(logs,z["logs"],atol=1e-12,rtol=0)
        max_error=max(max_error,float(np.max(np.abs(logs-z["logs"]))))
        si=ai=0
        for j,size in enumerate(length):
            idx=samples+j
            end=ai+size
            class_scores.append((float(logs[ai:end,2].mean()),float(second_class[ai:end].mean())))
            np.testing.assert_allclose(logs[ai:end].mean(axis=0),data["score"][idx],atol=1e-12,rtol=0)
            np.testing.assert_allclose(feature_sum(z["s"][si:si+size+1]), data["phi"][idx])
            assert z["utility"][j] == data["utility"][idx] and size == data["length"][idx]
            assert size<=H and (z["utility"][j]>0 or size==H)
            si+=size+1
            ai=end
        verify_native(z)
        samples+=n
        checked_steps+=len(a)
    assert samples==EPISODES
    keys=sampling_keys(generator(MASTER,2,pool),EPISODES)
    class_ids=[paired(s,LABELS,*keys) for s in np.array(class_scores).T]
    np.testing.assert_array_equal(*class_ids)
    np.testing.assert_array_equal(class_ids[0],readnp(folder/"queries_effect.npz")["ids"])
    return checked_steps,max_error


def run(manifest, root):
    cfg=json.loads(manifest.read_text())
    given=list(csv.DictReader((root/"runs.csv").open()))
    recalc=[]
    results=[]
    diagnostics=[]
    steps=0
    max_log_error=0.
    for i in range(POOLS):
        folder=root/f"pool_{i:02}"
        counts=json.loads((folder/"collection.json").read_text())
        data=readnp(folder/"pool.npz")
        R, score=data["utility"],data["score"]
        checked,err=check_replay(i,folder)
        assert checked==counts["steps"]
        steps+=checked
        max_log_error=max(max_log_error,err)
        keys=sampling_keys(generator(MASTER,2,i),EPISODES)
        for arm,col in zip(ARMS,(0,1,2,None)):
            expected=paired(None if col is None else score[:,col],LABELS,*keys)
            np.testing.assert_array_equal(expected,readnp(folder/f"queries_{arm}.npz")["ids"])
        for path in sorted(folder.glob("queries_*.npz")):
            arm=path.stem.split("_")[1]
            q=readnp(path)
            left,right=q["ids"].T
            assert len(np.unique(q["ids"]))==2*LABELS
            np.testing.assert_array_equal(q["y"],(1+np.sign(R[left]-R[right]))/2)
            diagnostics.append(dict(pool=i,arm=arm,success_timeout=int(np.sum((R[left]>0)!=(R[right]>0)))))
            key=weight_id(q["weights"])
            for repeat in range(REPEATS):
                row,=[r for r in given if (int(r["pool"]),int(r["repeat"]),r["arm"])==(i,repeat,arm)]
                assert key==row["weight_digest"]
                ev=readnp(folder/f"eval_{repeat}_{key}.npz")
                np.testing.assert_array_equal(ev["layouts"],cfg["bank"][4])
                vals=ev["native"]
                assert len(vals)==100
                np.testing.assert_allclose([vals.mean(),(vals>0).mean()],
                      [float(row["native_return"]),float(row["success"])])
                recalc.append(dict(pool=i,repeat=repeat,arm=arm,
                         native_return=float(vals.mean()),success=float((vals>0).mean())))
        count_keys=["pool","successes","picked_key","unlocked","steps","command_changes"]
        result={k:counts[k] for k in count_keys}
        # Rank one denotes the most likely full episode. Use the actual matched tie keys.
        for j,arm in enumerate(("A","B","effect")):
            order=np.lexsort((keys[0],-np.round(score[:,j],12)))
            ranks=np.empty(EPISODES,dtype=int)
            ranks[order]=np.arange(1,EPISODES+1)
            result[f"mean_goal_rank_{arm}"]=float(ranks[R>0].mean()) if np.any(R>0) else None
        results.append(result)
        print("Verified pool",i,flush=True)
    pools,report=summarize(recalc,diagnostics)
    reference=json.loads((root/"summary.json").read_text())
    for k,v in report.items():
        assert reference[k]==v,(k,v,reference[k])
    write_rows(root/"rank_and_drift.csv",results)
    savejson(root/"verification.json",dict(checked_pools=POOLS,checked_log_steps=steps,
             maximum_log_error=max_log_error,independent_native_episodes=2*(EPISODES//32)*POOLS,
             checked_arm_evaluations=len(recalc),all_primary_statistics_reproduced=True))


if __name__=="__main__":
    run(*(Path(arg) for arg in sys.argv[1:]))
