"""Verify the separate planning experiment from complete trajectories and saved evaluations."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

from audit_bottleneck import probability_tables
from bottleneck_learning import ARMS, LABELS, paired_summary
from bottleneck_planning import POOL_IDS, choice, evaluate
from bottleneck_rollouts import EPISODES, MASTER
from full_episode_completion import sampling_keys
from h6_env import GOAL, H
from h6_run import fit, generator, readnp, savejson
from query_audit_v6 import paired


def run(root):
    plans=json.loads((root/"plans.json").read_text())
    rows=list(csv.DictReader((root/"per_arm.csv").open()))
    verified_values={}
    labels={}
    steps=0
    reruns=0
    max_error=0.
    for pool in POOL_IDS:
        folder=root/f"pool_{pool}"
        R,F,S=[],[],[]
        for fp in sorted(folder.glob("shard_*.npz")):
            z=readnp(fp)
            sizes=z["length"]
            finals=np.cumsum(sizes+1)-1
            s=np.delete(z["s"],finals,axis=0)
            unique,lookup=np.unique(s[:,:-1],axis=0,return_inverse=True)
            lookup=lookup.ravel()
            pa,pb,ma,mb,c=np.stack([probability_tables(tuple(x)) for x in unique],axis=1)
            a,b=z["a"].T
            np.testing.assert_array_equal(c[lookup,a],c[lookup,b])
            own=np.log(np.c_[pa[lookup,a],pb[lookup,b],ma[lookup,a]])
            np.testing.assert_allclose(own,z["logp"],atol=1e-12,rtol=0)
            np.testing.assert_allclose(ma[lookup,a],mb[lookup,b],rtol=0,atol=1e-14)
            max_error=max(max_error,float(np.abs(own-z["logp"]).max()))
            steps+=len(s)
            i=0
            for j,n in enumerate(sizes):
                success=tuple(z["s"][finals[j],:2])==GOAL
                assert (z["utility"][j]>0)==success
                R.append(z["utility"][j])
                F.append((float(success),success*(1-n/H)))
                S.append(z["logp"][i:i+n].mean(axis=0))
                i+=n
        assert len(R)==EPISODES
        R,F,S=map(np.asarray,(R,F,S))
        keys=sampling_keys(generator(MASTER,2,pool),EPISODES)
        for arm,score in zip(ARMS,(S[:,0],S[:,1],S[:,2],None)):
            np.testing.assert_array_equal(paired(score,LABELS,*keys),readnp(folder/f"{arm}.npz")["ids"])
        rollout_cache={}
        original_b=readnp(folder/"B.npz")["ids"]
        for row in [r for r in rows if int(r["pool"])==pool]:
            arm=row["arm"]
            out=readnp(folder/f"{arm}.npz")
            ids=out["ids"]
            assert ids.shape==(128,2) and np.unique(ids).size==256
            if arm in ("restored","sham"):
                assert np.count_nonzero(np.any(ids!=original_b,axis=1))==1
            l,r=ids.T
            wins=np.sign(R[l]-R[r])
            np.testing.assert_array_equal(out["labels"],(1+wins)/2)
            n_label=int(np.sum((R[l]>0)!=(R[r]>0)))
            assert n_label==int(row["success_timeout"])
            labels[pool,arm]=n_label
            signed=[]
            for world,tag in [(1,"native"),(-1,"reversed")]:
                w=fit(F[l]-F[r],(1+world*wins)/2)
                np.testing.assert_allclose(w,out[f"{tag}_weights"])
                vals=out[f"{tag}_physical_returns"]
                np.testing.assert_array_equal(out["layouts"],plans["layouts"])
                assert len(vals)==100 and ((vals>=0)&(vals<=1)).all()
                for j in range(0,100,10):
                    plan=plans["shortest_paths"][j]
                    mode=choice(w,len(plan))
                    if (j,mode) not in rollout_cache:
                        rollout_cache[j,mode]=evaluate(pool,j,plans["layouts"][j],plan,mode)
                        reruns+=1
                    assert rollout_cache[j,mode]==vals[j]
                signed.append(float(world*vals.mean()))
                np.testing.assert_allclose(signed[-1],float(row[f"{tag}_return"]))
            verified_values[pool,arm]=signed[0],float(np.mean(signed))
            np.testing.assert_allclose(np.mean(signed),float(row["symmetric_return"]))
        print("Audited planning pool",pool,flush=True)
    reference=json.loads((root/"summary.json").read_text())
    for field,a,b,col in [("native_A_minus_B","A","B",0),("balanced_A_minus_B","A","B",1),
                          ("native_uniform_minus_B","uniform","B",0),
                          ("native_restored_minus_sham","restored","sham",0)]:
        delta=[verified_values[i,a][col]-verified_values[i,b][col] for i in POOL_IDS if (i,a) in verified_values]
        assert paired_summary(delta)==reference[field]
    extra=np.mean([labels[i,"A"]-labels[i,"B"] for i in POOL_IDS])
    assert float(extra)==reference["mean_extra_goal_labels"]
    savejson(root/"verification.json",dict(pools=len(POOL_IDS),checked_full_episode_pairs=len(POOL_IDS)*EPISODES,
            checked_log_steps=steps,largest_log_probability_error=max_error,
            independently_rerun_heldout_episodes=reruns,all_paired_statistics_reproduced=True))


if __name__=="__main__":
    run(Path(sys.argv[1]))
