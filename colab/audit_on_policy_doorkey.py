"""Verify saved DoorKey likelihoods, query labels, evaluation returns and pool contrasts."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

from h6_env import classes, reset, state, new_env
from on_policy_doorkey import SEEDS, Net, policies, readnp, summarize


def audit(root, checkpoints):
    torch.set_num_threads(1)
    runs=list(csv.DictReader((root/"runs.csv").open()))
    verified=[]
    output=[]
    layouts=json.loads((root/"layouts.json").read_text())
    assert set(layouts["replay"]).isdisjoint(layouts["evaluation"])
    for seed in SEEDS:
        nets=[]
        for q in (2,4):
            net=Net()
            net.load_state_dict(torch.load(checkpoints/f"seed_{seed}"/f"ppo_{q}.pt",
                                           weights_only=True,map_location="cpu")["model"])
            nets.append(net.eval())
        for pool in range(2):
            folder=root/f"seed_{seed}"/f"pool_{pool}"
            data=readnp(folder/"pool.npz")
            drift=json.loads((folder/"drift.json").read_text())
            n_steps=0
            checks=0
            largest_log_error=0.
            for sh in sorted(folder.glob("rollout_*.npz")):
                z=readnp(sh)
                assert set(z["layout"]).issubset(layouts["replay"])
                # Verify stored likelihoods for a fixed sample of actual commands in every shard.
                ends=np.cumsum(z["length"]+1)-1
                before=np.delete(z["states"],ends,axis=0)
                sample=np.arange(0,len(before),89)
                pa,pb,m,c=policies(*nets,before[sample])
                a,b=z["actions"][sample].T
                i=np.arange(len(sample))
                np.testing.assert_array_equal(c[i,a],c[i,b])
                expected=np.log(np.c_[pa[i,a],pb[i,b],m[i,c[i,a]]])
                largest_log_error=max(largest_log_error,float(np.abs(expected-z["logp"][sample]).max()))
                checks+=len(sample)
                n_steps+=len(before)
                # Replay both logged command streams independently for the first episode per shard.
                for j in range(2):
                    env=new_env()
                    obj=reset(env,z["layout"][0])
                    total=0.
                    for step,command in enumerate(z["actions"][:z["length"][0],j],1):
                        _,r,end,cut,_=env.step(int(command))
                        total+=r
                        np.testing.assert_array_equal(state(env,*obj),z["states"][step])
                        assert (end or cut)==(step==z["length"][0])
                    env.close()
                    assert total==z["utility"][0]
            assert largest_log_error<1e-5 and n_steps==drift["steps"]
            episode_changes=[]
            pair_changes=[]
            non_ties=[[],[]]
            for draw in range(2):
                selected=[]
                for j,arm in enumerate("AB"):
                    training=readnp(folder/f"draw_{draw}"/arm/"training.npz")
                    ids=training["ids"]
                    assert ids.shape==(128,2) and len(np.unique(ids))==256
                    left,right=ids.T
                    np.testing.assert_array_equal(training["y"],(1+np.sign(data["utility"][left]-data["utility"][right]))/2)
                    non_ties[j].append(np.count_nonzero(training["y"][96:]!=.5))
                    selected.append(ids)
                a,b=selected
                np.testing.assert_array_equal(a[:96],b[:96])
                episode_changes.append(64-len(np.intersect1d(a[96:],b[96:])))
                pairs=[{tuple(sorted(pair)) for pair in ids[96:]} for ids in (a,b)]
                pair_changes.append(32-len(pairs[0]&pairs[1]))
            arm_returns={a:[] for a in "AB"}
            for row in runs:
                if int(row["seed"])!=seed or int(row["pool"])!=pool:
                    continue
                arm=row["arm"]
                draw,repeat=int(row["draw"]),int(row["repeat"])
                saved=readnp(folder/f"draw_{draw}"/arm/f"ppo_{repeat}"/"eval.npz")
                np.testing.assert_array_equal(saved["layouts"],layouts["evaluation"])
                vals=saved["returns"]
                assert len(vals)==100
                np.testing.assert_allclose([vals.mean(),(vals>0).mean()],
                                           [float(row["native_return"]),float(row["success"])])
                arm_returns[arm].append(vals.mean())
                verified.append(dict(seed=seed,pool=pool,draw=draw,repeat=repeat,arm=arm,native_return=float(vals.mean())))
            output.append(dict(seed=seed,pool=pool,**drift,
                actual_disagreement=drift["command_changes"]/n_steps,
                avg_replaced_episodes_64=np.mean(episode_changes),avg_replaced_pairs_32=np.mean(pair_changes),
                completion_nonties_A=np.mean(non_ties[0]),completion_nonties_B=np.mean(non_ties[1]),
                J_A=np.mean(arm_returns["A"]),J_B=np.mean(arm_returns["B"]),
                loss=np.mean(arm_returns["A"])-np.mean(arm_returns["B"]),
                recomputed_log_rows=checks,max_log_error=largest_log_error))
    assert summarize(verified)==json.loads((root/"summary.json").read_text())
    with (root/"verified_pools.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=output[0].keys())
        writer.writeheader()
        writer.writerows(output)
    return output


if __name__=="__main__":
    print(json.dumps(audit(*(Path(p) for p in sys.argv[1:])),indent=2))
