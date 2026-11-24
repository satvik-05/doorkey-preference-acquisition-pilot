"""Frozen Walker Walk acquisition screen. No online reward or preference learning."""
import csv
import json
import importlib.metadata as metadata
from pathlib import Path

import numpy as np
from dm_control import suite
from scipy.stats import t

OUT = Path(__file__).resolve().parents[1]/"results/walker_segment_screen"
LENGTH, CANDIDATES, DRAWS, QUERIES = 50, 400, 2000, 10
SIGMA = .45


def obs_features(obs):
    return np.r_[1.,obs["orientations"],obs["height"],np.tanh(obs["velocity"]/4)]


def physical_step(env,obs,w,rng):
    mu = np.clip(w @ obs_features(obs),-3.,3.)
    noise = rng.normal(size=len(mu))
    z = mu + SIGMA*noise
    step = env.step(np.tanh(z))
    return step, logdensity(z,noise,SIGMA).sum()


def logdensity(z,noise,std):
    log_derivative = 2*(np.log(2)-z-np.logaddexp(0,-2*z))
    return -.5*noise**2-np.log(std)-.5*np.log(2*np.pi)-log_derivative


def collector():
    rng=np.random.default_rng(11001)
    env=suite.load("walker","walk",task_kwargs={"random":100})
    shape=(env.action_spec().shape[0],len(obs_features(env.reset().observation)))
    env.close()
    mean=np.zeros(shape)
    sd=np.full(shape,.5)
    for generation in range(4):
        candidates=rng.normal(mean,sd,size=(20,*shape))
        scores=[]
        for w in candidates:
            env=suite.load("walker","walk",task_kwargs={"random":200+generation})
            step=env.reset()
            action_rng=np.random.default_rng(300+generation)
            total=0.
            for _ in range(200):
                step,_=physical_step(env,step.observation,w,action_rng)
                total+=step.reward
            scores.append(total)
            env.close()
        elite=candidates[np.argsort(scores)[-4:]]
        mean=elite.mean(axis=0)
        sd=np.maximum(.08,elite.std(axis=0))
    return mean


def pool_data(pool,w):
    rng,noise_rng,sample_rng=[np.random.default_rng([11002,pool,k]) for k in range(3)]
    env=suite.load("walker","walk",task_kwargs={"random":11000+pool})
    episodes=[]
    for _ in range(16):
        step=env.reset()
        rows=[]
        while not step.last():
            height=float(step.observation["height"])
            step,lp=physical_step(env,step.observation,w,rng)
            noise=noise_rng.normal()
            sd=.3+.6*np.clip(height/1.2,0,1)
            rows.append([step.reward,lp,logdensity(.6*noise,noise,.6),logdensity(sd*noise,noise,sd)])
        episodes.append(rows)
    env.close()
    data=np.array(episodes)
    ep=sample_rng.integers(len(episodes),size=CANDIDATES)
    start=sample_rng.integers(data.shape[1]-LENGTH,size=CANDIDATES)
    reward,physical,constant,height=data[ep[:,None],start[:,None]+np.arange(LENGTH)].mean(axis=1).T
    dims=w.shape[0]
    scores=np.array([physical/dims,(physical+constant)/(dims+1),(physical+height)/(dims+1)])
    return ep,start,reward,scores


def screen(pool,w):
    ep,start,reward,scores=pool_data(pool,w)
    methods=("physical","constant","height")
    n=len(reward)
    order=np.argsort(reward,kind="stable")
    high=np.zeros(n,bool); high[order[-n//4:]]=True
    low=np.zeros(n,bool); low[order[:n//4]]=True
    rng=np.random.default_rng([11003,pool])
    tie=rng.random(n)
    races=rng.exponential(size=(DRAWS,n))
    pairing=rng.random((DRAWS,n))
    ids_all=[]
    row=dict(pool=pool,minimum=reward.min(),maximum=reward.max(),at_least_08=int((reward>=.8).sum()),
             tied_lower_cutoff=bool(reward[order[n//4-1]]==reward[order[n//4]]),
             tied_upper_cutoff=bool(reward[order[-n//4-1]]==reward[order[-n//4]]))
    for method,sc in zip(methods,scores):
        ranks=np.argsort(np.lexsort((tie,-sc)))+1
        # Independent exponential clocks produce successive weighted sampling without replacement.
        ids=np.argpartition(races*ranks,2*QUERIES-1,axis=1)[:,:2*QUERIES]
        ids=np.take_along_axis(ids,np.argsort(np.take_along_axis(pairing,ids,axis=1),axis=1),axis=1)
        a,b=ids[:,::2],ids[:,1::2]
        counts=((high[a]&low[b])|(low[a]&high[b])).mean(axis=1)
        row[method+"_informative"]=counts.mean()
        row[method+"_high_fraction"]=high[ids].mean()
        row[method+"_absolute_high_fraction"]=(reward[ids]>=.8).mean()
        row[method+"_return_span"]=np.abs(reward[a]-reward[b]).mean()
        if ids_all:
            base=ids_all[0]
            row[method+"_replaced"]=1-(ids[:,:,None]==base[:,None,:]).any(axis=2).mean()
        ids_all.append(ids)
    np.savez_compressed(OUT/f"pool_{pool:02}.npz",episode=ep,start=start,mean_reward=reward,scores=scores,
                        selected=np.asarray(ids_all,dtype=np.int16))
    return row


if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    w=collector()
    np.save(OUT/"physical_policy.npy",w)
    rows=[screen(i,w) for i in range(12)]
    with (OUT/"pools.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader();writer.writerows(rows)
    summary={"versions":{k:metadata.version(k) for k in ("dm-control","mujoco","numpy","scipy")}}
    for m in ("physical","constant","height"):
        vals=np.array([r[m+"_informative"] for r in rows])
        delta=vals-[r["physical_informative"] for r in rows]
        se=delta.std(ddof=1)/np.sqrt(len(delta))
        summary[m]=dict(fraction=vals.mean(),delta=delta.mean(),interval95=(delta.mean()+np.array([-1,1])*t.ppf(.975,11)*se).tolist())
    summary["go"]=bool(summary["constant"]["delta"]<=-.02 and summary["constant"]["interval95"][1]<0)
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2))
    print(summary,flush=True)
