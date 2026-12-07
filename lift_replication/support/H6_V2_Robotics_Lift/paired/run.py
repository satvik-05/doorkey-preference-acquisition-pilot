"""Run from any directory. Environments and action RNGs are seeded independently per episode."""
from pathlib import Path
import argparse, csv, json, random, sys
import numpy as np
import torch
import h5py
from scipy.special import log_ndtr
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent))
from lift import DATA,H,environment,inputs,model,params,physical
CHECKS=(25,100,400,1600)
FAMILIES=(814,927)
def train():
    xs=[];ys=[]
    with h5py.File(DATA) as f:
        for key in sorted(f['data'],key=lambda k:int(k.split('_')[-1])):
            d=f['data'][key];hit=np.flatnonzero(d['rewards'][:]>0)
            if len(hit):
                end=hit[0]+1;xs.append(inputs(d['obs'],True)[:end]);ys.append(d['actions'][:end])
    x=torch.from_numpy(np.concatenate(xs)).float()
    center=x.mean(0);scale=x.std(0).clamp_min(.001);x=(x-center)/scale
    y=torch.atanh(torch.from_numpy(np.concatenate(ys)).float().clamp(-.9999,.9999))
    for seed in FAMILIES:
        torch.manual_seed(seed);net=model(x.shape[1]);opt=torch.optim.Adam(net.parameters(),lr=.0005)
        for step in range(1,max(CHECKS)+1):
            ids=torch.randint(len(x),(256,));mu,ls=params(net,x[ids])
            loss=(ls+.5*((y[ids]-mu)*torch.exp(-ls)).square()).mean()
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5.);opt.step()
            if step in CHECKS:torch.save(dict(net=net.state_dict(),center=center,scale=scale),P/f'{seed}-{step}.pt')
def setseed(seed):
    random.seed(seed);np.random.seed(seed)
def reset(env,seed):
    setseed(seed);env.rng=np.random.default_rng(seed)
    return env.reset()
def new(seed):
    setseed(seed)
    return environment(seed)
def equal(a,b):
    if not np.array_equal(a,b):raise RuntimeError('Matched simulators diverged')
def rollout(envs,net,center,scale,seed):
    observations=[reset(e,seed) for e in envs]
    paired=len(envs)==2
    rng=np.random.default_rng([seed,7707]);scores=np.zeros(3);changed=0;means=np.zeros(2)
    if paired:equal(physical(envs[0]),physical(envs[1]))
    for t in range(1,H+1):
        x=inputs(observations[0])
        if paired:equal(x,inputs(observations[1]))
        z=torch.from_numpy(((x-center)/scale).astype(np.float32))
        mu,ls=params(net,z);mu,ls=mu.numpy(),ls.numpy()
        eps=rng.normal(size=7);v=mu+np.exp(ls)*eps;a=np.tanh(v);b=a.copy()
        g=abs(a[-1]);slope=1.75 if g<.5 else .25
        b[-1]=np.sign(a[-1])*(1.75*g if g<.5 else .875+.25*(g-.5))
        assert np.sign(a[-1])==np.sign(b[-1])
        changed+=int(a[-1]!=b[-1]);means += [g,abs(b[-1])]
        # Finish and score the realized path even in pools with no successful episode.
        density=-.5*(eps**2+np.log(2*np.pi))-ls-2*(np.log(2)-v-np.logaddexp(0,-2*v))
        raw=density.sum()
        scores += (raw,raw-np.log(slope),density[:-1].sum()+log_ndtr(np.sign(a[-1])*mu[-1]/np.exp(ls[-1])))
        outcomes=[]
        for i,(env,cmd) in enumerate(zip(envs,(a,b))):
            observations[i],r,done,_=env.step(cmd)
            outcomes.append((r,done,bool(env._check_success())))
        if paired:
            equal(physical(envs[0]),physical(envs[1]))
            equal(inputs(observations[0]),inputs(observations[1]))
            if outcomes[0]!=outcomes[1]:raise RuntimeError('Outcome mismatch')
        _,done,hit=outcomes[0]
        if done or hit:break
    return dict(reset_seed=seed,length=t,success=int(hit),changed=changed,mag_A=means[0]/t,mag_B=means[1]/t,
                A=scores[0]/t,B=scores[1]/t,effect=scores[2]/t)
def run(family,step,phase,pool,offset,n):
    weights=torch.load(P/f'{family}-{step}.pt',weights_only=True)
    net=model(len(weights['center']));net.load_state_dict(weights['net']);net.eval()
    envs=[new(697) for _ in range(2 if phase=='eval' else 1)]
    path=P/f'{phase}-{family}-{step}-{pool}-{offset}.csv'
    if path.exists():
        with path.open() as f: assert len(list(csv.DictReader(f)))==n
        return
    rows=[]
    with torch.inference_mode():
        for episode in range(offset,offset+n):
            seed=int(np.random.SeedSequence([family,221 if phase=='dev' else 556,pool,episode]).generate_state(1)[0])
            rows.append(dict(family=family,step=step,pool=pool,episode=episode,**rollout(envs,net,weights['center'].numpy(),weights['scale'].numpy(),seed)))
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    tmp.replace(path)
    for env in envs:env.close()
    print(path.name,sum(r['success'] for r in rows),flush=True)
def work(job):return run(*job)
def pipeline():
    import multiprocessing as mp
    train()
    selected={}
    with mp.get_context('spawn').Pool(4,initializer=init) as workers:
        for step in CHECKS:
            remaining=[s for s in FAMILIES if s not in selected]
            jobs=[(s,step,'dev',0,i,10) for s in remaining for i in range(0,40,10)]
            workers.map(work,jobs,chunksize=1)
            for s in remaining:
                hits=count(s,step)
                if hits in (1,2):selected[s]=step
            if len(selected)==2:break
        for s in FAMILIES:
            if s not in selected:selected[s]=min(CHECKS,key=lambda step:abs(count(s,step)/40-.03))
        (P/'selection.json').write_text(json.dumps(selected,indent=2))
        print('selected',selected,flush=True)
        jobs=[(s,selected[s],'eval',pool,i,16) for s in FAMILIES for pool in range(3) for i in range(0,128,16)]
        workers.map(work,jobs,chunksize=1)
def count(s,step):
    rows=[]
    for p in P.glob(f'dev-{s}-{step}-0-*.csv'):
        with p.open() as f:rows.extend(csv.DictReader(f))
    assert len(rows)==40
    return sum(int(r['success']) for r in rows)
def init():torch.set_num_threads(1)
if __name__=='__main__':
    init();pipeline()

