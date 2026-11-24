"""Whole-episode H6 primary pilot. Entrypoint: python h6_run.py --out PATH."""
import argparse, csv, hashlib, importlib.metadata as md, json, os, platform, sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_softmax, logsumexp
import torch
from torch import nn
from torch.distributions import Categorical
from h6_env import *

def savejson(p,data):
    q=p.with_suffix(".tmp");q.write_text(json.dumps(data,indent=2,allow_nan=False));q.replace(p)
def npz(p,**d):
    q=p.with_suffix(".part")
    with q.open("wb") as f:np.savez_compressed(f,**d)
    q.replace(p)
def readnp(p):
    with np.load(p,allow_pickle=False) as f:return dict(f)
def info(*a):print(*a,flush=True)
def generator(*parts):return np.random.default_rng(np.random.SeedSequence(list(parts)))

class Net(nn.Module):
    def __init__(self):
        super().__init__();self.body=nn.Sequential(nn.Linear(14,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh())
        self.actor=nn.Linear(64,7);self.critic=nn.Linear(64,1)
    def forward(self,x):
        h=self.body(x);return self.actor(h),self.critic(h).squeeze(-1)
def tensor(x):return torch.as_tensor(x,dtype=torch.float32)

def train(seed,bank,path,smoke):
    torch.manual_seed(seed); model=Net(); opt=torch.optim.Adam(model.parameters(),lr=.0003)
    snapshots=[]; ne=4; horizon=8 if smoke else 250; batches=1 if smoke else 25
    for quarter in range(4):
        dest=path/f'ppo_{quarter+1}.pt'
        if dest.exists():
            d=torch.load(dest,map_location='cpu',weights_only=True)
            model.load_state_dict(d['model']);opt.load_state_dict(d['opt'])
        else:
            # Fixed restart at quarter boundaries, independent of disconnects.
            rng=generator(seed,1,quarter);torch.manual_seed(int(rng.integers(2**30)))
            envs=[new_env() for _ in range(ne)]
            dk=[reset(e,rng.choice(bank)) for e in envs]; successes=0
            for batch in range(batches):
                xx=[]; aa=[]; ll=[]; vv=[]; rr=[]; mask=[]
                for j in range(horizon):
                    x=tensor(encode([state(e,*g) for e,g in zip(envs,dk)]))
                    with torch.no_grad():
                        logits,val=model(x);dist=Categorical(logits=logits);ac=dist.sample();lp=dist.log_prob(ac)
                    rewards=[]; live=[]
                    for i,e in enumerate(envs):
                        _,r,term,cut,_=e.step(int(ac[i]));rewards.append(r);live.append(not(term or cut))
                        if term or cut:
                            successes+=int(term);dk[i]=reset(e,rng.choice(bank))
                    xx.append(x);aa.append(ac);ll.append(lp);vv.append(val);rr.append(tensor(rewards));mask.append(tensor(live))
                with torch.no_grad():_,nv=model(tensor(encode([state(e,*g) for e,g in zip(envs,dk)])))
                adv=[];carry=torch.zeros(ne)
                for j in reversed(range(horizon)):
                    carry=rr[j]+.99*mask[j]*nv-vv[j]+.99*.95*mask[j]*carry;adv.append(carry);nv=vv[j]
                ad=torch.cat(adv[::-1]);ret=ad+torch.cat(vv);ad=(ad-ad.mean())/(ad.std()+1e-8)
                x,a,old=torch.cat(xx),torch.cat(aa),torch.cat(ll)
                for epoch in range(4):
                    for idx in torch.randperm(len(a)).split(128):
                        lo,val=model(x[idx]);dist=Categorical(logits=lo);ratio=(dist.log_prob(a[idx])-old[idx]).exp()
                        loss=-torch.minimum(ratio*ad[idx],ratio.clamp(.8,1.2)*ad[idx]).mean()+.5*(val-ret[idx]).square().mean()-.01*dist.entropy().mean()
                        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),.5);opt.step()
            for e in envs:e.close()
            tmp=dest.with_suffix('.part');torch.save(dict(model=model.state_dict(),opt=opt.state_dict()),tmp);tmp.replace(dest)
            info('collector',seed,'checkpoint',quarter+1,'training successes',successes)
        if quarter in (1,3):
            frozen=Net();frozen.load_state_dict(model.state_dict());snapshots.append(frozen.eval())
    return snapshots

def replay(seed,bank,path,early,n):
    # Batch concurrent episodes without changing the number sampled from any layout.
    shards=[]
    for start in range(0,n,16):
        p=path/f'replay_{start:04}.npz';shards.append(p)
        if p.exists():continue
        ids=list(range(start,min(n,start+16)));envs=[new_env() for _ in ids]
        rng=[generator(seed,2,i) for i in ids]; layouts=[int(g.choice(bank)) for g in rng]
        dk=[reset(e,l) for e,l in zip(envs,layouts)]; states=[[state(e,*k)] for e,k in zip(envs,dk)]
        acts=[[] for _ in ids]; returns=np.zeros(len(ids));done=np.zeros(len(ids),bool);flags=np.zeros((len(ids),2),bool)
        while not done.all():
            active=np.flatnonzero(~done)
            with torch.no_grad():pr=modelprob(early,[states[i][-1] for i in active])
            for row,i in enumerate(active):
                a=min(6,int(np.searchsorted(pr[row].cumsum(),rng[i].random())))
                _,r,term,cut,_=envs[i].step(a);acts[i].append(a);states[i].append(state(envs[i],*dk[i]));returns[i]+=r
                done[i]=term or cut;flags[i]=[term,cut]
        for e in envs:e.close()
        lengths=np.array([len(x) for x in acts]);assert np.all((returns>0)==flags[:,0]) and np.all(lengths[returns==0]==H)
        npz(p,s=np.concatenate(states).astype('int16'),a=np.concatenate(acts).astype('int8'),length=lengths,
            r=returns,flags=flags,layout=layouts)
        if start%128==0:info('replay',seed,start+len(ids),'/',n)
    return shards
def modelprob(model,states):
    logits,_=model(tensor(encode(states)));return logits.double().softmax(-1).numpy()

def scores(shards,early,late):
    out=[]; feats=[]; rewards=[]; lengths=[];tvs=[]
    for p in shards:
        d=readnp(p);si=ai=0
        for n,r in zip(d['length'],d['r']):
            ss=d['s'][si:si+n+1]; a=d['a'][ai:ai+n];si+=n+1;ai+=n
            with torch.no_grad():pe=modelprob(early,ss[:-1]);pf=modelprob(late,ss[:-1])
            c=np.stack([classes(s) for s in ss[:-1]]);rows=np.arange(n)
            me=np.zeros_like(pe);mf=np.zeros_like(pf)
            np.add.at(me,(rows[:,None],c),pe);np.add.at(mf,(rows[:,None],c),pf)
            ce=np.take_along_axis(me,c,axis=1);cf=np.take_along_axis(mf,c,axis=1)
            hybrid=pe/ce*cf
            mh=np.zeros_like(pe);np.add.at(mh,(rows[:,None],c),hybrid)
            assert np.allclose(mh,mf,atol=1e-12,rtol=1e-12)
            v=np.stack([hybrid[rows,a],pf[rows,a],cf[rows,a],mh[rows,c[rows,a]]])
            out.append(np.log(v).mean(1));tvs.append(np.abs(hybrid-pf).sum(axis=1).mean()/2)
            feats.append(feature_sum(ss));rewards.append(r);lengths.append(n)
    return dict(score=np.array(out),phi=np.array(feats),utility=np.array(rewards),length=np.array(lengths),tv=np.array(tvs))

def acquire(sc,k,tie,race,pair):
    if sc is None:weights=np.ones(len(tie))
    else:
        order=np.lexsort((tie,-np.round(sc,12)));weights=np.empty(len(tie));weights[order]=1/np.arange(1,len(tie)+1)
    ids=np.argsort(race/weights)[:2*k];ids=ids[np.argsort(pair[ids])]
    assert len(np.unique(ids))==2*k
    return ids.reshape(-1,2)

def fit(x,y):
    def objective(w):
        z=x@w;return np.logaddexp(0,z).sum()-y@z+.5*w@w,x.T@(expit(z)-y)+w
    res=minimize(objective,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':500})
    if not res.success:raise RuntimeError(res.message)
    return res.x

def rollout(e,dk,kind,rng,first=None):
    ss=[state(e,*dk)];R=0
    while True:
        a=first if len(ss)==1 and first is not None else controller(ss[-1],kind,rng)
        _,r,end,cut,_=e.step(a);R+=r;ss.append(state(e,*dk))
        if end or cut:break
    return feature_sum(ss),R

def library(seed,bank,reps,p):
    if p.exists():return readnp(p)
    e=new_env();features=[];rewards=[]
    for k in range(len(CONTROLLERS)):
        ff=[];rr=[]
        for l in bank:
            for j in range(reps):
                f,r=rollout(e,reset(e,l),k,generator(seed,5,l,j));ff.append(f);rr.append(r)
        features.append(np.mean(ff,axis=0));rewards.append(rr)
    e.close();npz(p,phi=features,r=rewards);return readnp(p)

def panel(seed,bank):
    # Counterfactual decision diagnostic on separate layouts, not training queries.
    e=new_env(); diffs=[];ground=[]
    for l in bank:
        dk=reset(e,l)
        for t in range(H):
            s=state(e,*dk);a=route(s[:-1])
            if a in (3,5):
                check_classes(e,*dk);samples=[]
                for first in [a,0]:
                    clone,cd,ck=copy.deepcopy((e,*dk))
                    samples.append(rollout(clone,(cd,ck),2,generator(seed,8,l,t),first));clone.close()
                diffs.append(samples[0][0]-samples[1][0]);ground.append(np.sign(samples[0][1]-samples[1][1]))
            _,_,end,cut,_=e.step(a)
            if end or cut:break
    e.close();return np.array(diffs),np.array(ground)

def analyze(seed,data,trainbank,testbank,panelbank,path,k):
    score,phi,R=data['score'],data['phi'],data['utility'];n=len(R)
    # Fixed feature scaling independent of labels and common to all arms.
    scale=np.maximum(phi.std(axis=0),1.0)
    rng=generator(seed,3);args=(k,rng.random(n),rng.exponential(size=n),rng.random(n))
    pairs={a:acquire(s,*args) for a,s in zip('ABCD',[score[:,0],score[:,1],score[:,2],None])}
    assert np.array_equal(acquire(score[:,3],*args),pairs['C'])
    assert np.array_equal(acquire(score[:,0].copy(),*args),pairs['A'])
    counts=np.unique(R,return_counts=True)[1]
    res=dict(seed=seed,n=n,k=k,success=float(np.mean(R>0)),weighted_tv=float(np.average(data['tv'],weights=data['length'])),
        expected_uniform_nonties=float(k*(1-(counts@(counts-1))/(n*(n-1)))),
        replaced=float(1-len(np.intersect1d(pairs['A'],pairs['B']))/(2*k)),arms={})
    for a,ij in pairs.items():
        i,j=ij.T;y=(1+np.sign(R[i]-R[j]))/2
        res['arms'][a]=dict(nonties=int(sum(y!=.5)),selected_goal_fraction=float(np.mean(R[ij]>0)))
        npz(path/f'queries_{a}.npz',ids=ij,y=y)
    if counts.size==1:
        res['status']='all tied; reward fitting skipped';return res
    plan=library(seed,trainbank,4,path/'planning.npz')
    test=library(seed,testbank,1,path/'evaluation.npz')
    dx,dy=panel(seed,panelbank);mask=dy!=0
    rg=generator(seed,9);held=rg.permutation(len(testbank)*len(CONTROLLERS))
    # Evaluate preference prediction on independent actual episodes, not replay.
    e=new_env();hf=[];hr=[]
    for id in held:
        l=testbank[id%len(testbank)];f,r=rollout(e,reset(e,l),id//len(testbank),generator(seed,10,int(id)));hf.append(f);hr.append(r)
    e.close();hf=np.asarray(hf);hr=np.asarray(hr)
    hx=(hf[::2]-hf[1::2])/scale;hy=(1+np.sign(hr[::2]-hr[1::2]))/2
    models={}
    for a,ij in pairs.items():
        i,j=ij.T;x=(phi[i]-phi[j])/scale;y=(1+np.sign(R[i]-R[j]))/2;w=fit(x,y)
        values=plan['phi']@(w/scale);chosen=int(np.argmax(values));truth=test['r'][chosen]
        models[a]=w
        z=hx@w; margin=(dx[mask]@(w/scale))*dy[mask]
        res['arms'][a].update(controller=chosen,native_return=float(truth.mean()),success=float(np.mean(truth>0)),
            panel_n=int(mask.sum()),panel_accuracy=float(((margin>1e-10)+.5*(abs(margin)<=1e-10)).mean()) if mask.any() else None,
            preference_loss=float(np.mean(np.logaddexp(0,z)-hy*z)))
    # Reconsume A's saved ordered IDs and teacher labels through the identical downstream path.
    duplicate=readnp(path/'queries_A.npz');i,j=duplicate['ids'].T
    wa=fit((phi[i]-phi[j])/scale,duplicate['y'])
    assert np.allclose(models['A'],wa) and int(np.argmax(plan['phi']@(wa/scale)))==res['arms']['A']['controller']
    npz(path/'models.npz',scale=scale,**models)
    res.update(status='fit',delta=res['arms']['B']['native_return']-res['arms']['A']['native_return'],
               library_spread=float(np.ptp(test['r'].mean(1))),uninformed_return=float(test['r'].mean()))
    return res

def run(out,smoke=False):
    torch.set_num_threads(1);seeds=[103] if smoke else [103,211,307];n,k=(16,4) if smoke else (1024,128)
    bank=banks(len(seeds),smoke);root=Path(out);root.mkdir(parents=True,exist_ok=True)
    config=dict(seeds=seeds,episodes=n,labels=k,horizon=H,bank=bank,smoke=smoke,collector_steps=128 if smoke else 100000,
      versions={p:md.version(p) for p in ['minigrid','gymnasium','torch','numpy','scipy']},python=platform.python_version(),
      source=[hashlib.sha256((Path(__file__).parent/f).read_bytes()).hexdigest() for f in ['h6_env.py','h6_run.py']])
    mp=root/'manifest.json'
    if mp.exists() and json.loads(mp.read_text())!=config:raise RuntimeError('Existing output belongs to a different run/version. Choose a new output folder.')
    savejson(mp,config); results=[]
    for u,seed in enumerate(seeds):
        p=root/f'seed_{seed}';p.mkdir(exist_ok=True);result=p/'result.json'
        if not result.exists():
            start=time.monotonic();e=new_env();check_classes(e,*reset(e,bank[0][0]));e.close()
            early,late=train(seed,bank[0],p,smoke)
            shards=replay(seed,bank[1],p,early,n)
            if not (p/'scores.npz').exists():npz(p/'scores.npz',**scores(shards,early,late))
            r=analyze(seed,readnp(p/'scores.npz'),bank[2],bank[4+u],bank[3],p,k)
            r['seconds_this_attempt']=round(time.monotonic()-start,2);savejson(result,r)
        results.append(json.loads(result.read_text()));info('seed result:',results[-1])
    rows=[dict(seed=r['seed'],arm=a,status=r['status'],**v) for r in results for a,v in r['arms'].items()]
    with (root/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)));w.writeheader();w.writerows(rows)
    fitted=[r for r in results if r['status']=='fit'];deltas=[r['delta'] for r in fitted]
    from scipy.stats import t
    mean=float(np.mean(deltas)) if deltas else None
    half=float(t.ppf(.975,len(deltas)-1)*np.std(deltas,ddof=1)/np.sqrt(len(deltas))) if len(deltas)>1 else None
    summary=dict(development_only=True,fit_seeds=len(fitted),paired_return_B_minus_A=deltas,
        mean_over_fitted_seeds=mean,descriptive_t_interval=[mean-half,mean+half] if half is not None else None,
        coverage_pass=bool(np.median([r['arms']['D']['nonties'] for r in results])>=k/8),
        allocation_pass=bool(np.median([r['replaced'] for r in results])>=.05),
        learning_pass=len(fitted)==len(results) and bool(np.mean([r['arms']['D']['native_return']-r['uninformed_return'] for r in fitted])>=.05))
    savejson(root/'summary.json',summary);info('development summary:',summary)
    return results
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--smoke',action='store_true')
    args=ap.parse_args();run(args.out,args.smoke)
