"""Audit the offline archive, fit one stochastic collector, and evaluate fresh Lift rollouts."""
import argparse, csv, hashlib, json, os, random
from pathlib import Path
import h5py
import numpy as np
import torch
from torch import nn
from scipy.special import log_ndtr

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'lift_mg.hdf5'
KEYS=('robot0_eef_pos','robot0_gripper_qpos','object')
H=150
def write(name,x):
    (ROOT/name).write_text(json.dumps(x,indent=2))
def inputs(obs, archive=False):
    return np.concatenate([np.asarray(obs['object-state' if k=='object' and not archive else k]) for k in KEYS],axis=-1)
def model(dim):
    return nn.Sequential(nn.Linear(dim,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU(),nn.Linear(128,14))
def params(net,x):
    mean,scale=net(x).chunk(2,dim=-1)
    return mean,scale.clamp(-4,1)
def train():
    counts=[]; variation=[]; values=[]; X=[]; Y=[]; fields=set()
    with h5py.File(DATA) as f:
        for name in sorted(f['data'],key=lambda s:int(s.split('_')[-1])):
            d=f['data'][name]; a=d['actions'][:]; g=a[:,-1]; r=d['rewards'][:]
            hit=bool(np.any(r>0))
            counts.append(hit);values.append(g);fields.update(d.keys())
            variation.append(any(np.ptp(g[g*sign>0])>.1 for sign in (-1,1) if np.sum(g*sign>0)>1))
            if hit:
                end=np.flatnonzero(r>0)[0]+1
                X.append(inputs(d['obs'],True)[:end]);Y.append(a[:end])
    g=np.concatenate(values)
    write('archive_audit.json',dict(episodes=len(counts),successes=sum(counts),commands=len(g),within_sign_range_above_01=int(sum(variation)),gripper_quantiles=np.quantile(g,[0,.1,.5,.9,1]).tolist(),fields=sorted(fields),sha256=hashlib.file_digest(DATA.open('rb'),'sha256').hexdigest()))
    x=torch.from_numpy(np.concatenate(X)).float(); a=torch.from_numpy(np.concatenate(Y)).float()
    center=x.mean(0); scale=x.std(0).clamp_min(.001); x=(x-center)/scale
    y=torch.atanh(a.clamp(-.9999,.9999))
    torch.manual_seed(727); net=model(x.shape[1]);opt=torch.optim.Adam(net.parameters(),lr=.0005)
    for i in range(4000):
        idx=torch.randint(len(x),(256,));mu,ls=params(net,x[idx])
        loss=(ls+.5*((y[idx]-mu)*torch.exp(-ls)).square()).mean()
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),5.);opt.step()
    torch.save(dict(net=net.state_dict(),center=center,scale=scale),ROOT/'collector.pt')
def environment(seed):
    import robosuite
    with h5py.File(DATA) as f: kw=json.loads(f['data'].attrs['env_args'])['env_kwargs']
    kw.update(use_camera_obs=False,has_renderer=False,has_offscreen_renderer=False,hard_reset=False,horizon=H)
    env=robosuite.make('Lift',**kw)
    env.rng=np.random.default_rng(seed)
    return env
def physical(env):
    return np.r_[env.sim.data.qpos.copy(),env.sim.data.qvel.copy(),env.sim.data.ctrl.copy(),env.sim.data.qacc_warmstart.copy()]
def alias():
    records=[]
    for sign in (-1,1):
        envs=[]
        for _ in range(2):
            random.seed(190);np.random.seed(190);env=environment(190);env.reset();envs.append(env)
        errors=[]; flags=[]
        assert np.array_equal(physical(envs[0]),physical(envs[1]))
        for t in range(12):
            outputs=[]
            for env,mag in zip(envs,(.2,.9)):
                ac=np.array([.03,0,-.04,0,0,0,sign*mag if t==0 else (-1 if t>=6 else 1)])
                _,r,done,_=env.step(ac)
                outputs.append((r,done,env._check_success()))
            errors.append(float(np.max(abs(physical(envs[0])-physical(envs[1])))));flags.append(outputs[0]==outputs[1])
        records.append(dict(sign=sign,steps=len(errors),max_difference=max(errors),outcomes_equal=all(flags)))
        for e in envs:e.close()
    write('equivalence.json',records)
    assert all(s['max_difference']==0 and s['outcomes_equal'] for s in records)
def collect(seed,n):
    weights=torch.load(ROOT/'collector.pt',weights_only=True)
    net=model(len(weights['center']));net.load_state_dict(weights['net']);net.eval()
    center,scale=(weights[k].numpy() for k in ('center','scale'))
    rng=np.random.default_rng(seed); random.seed(seed);np.random.seed(seed)
    e=environment(seed);rows=[]
    with torch.inference_mode():
        for episode in range(n):
            obs=e.reset();scores=[];gs=[];hit=False
            for t in range(H):
                z=torch.from_numpy(((inputs(obs)-center)/scale).astype(np.float32))
                mean,ls=params(net,z);mean,ls=mean.numpy(),ls.numpy()
                eps=rng.normal(size=7);v=mean+np.exp(ls)*eps;cmd=np.tanh(v)
                density=-.5*(eps**2+np.log(2*np.pi))-ls-2*(np.log(2)-v-np.logaddexp(0,-2*v))
                log_sign=log_ndtr(np.sign(cmd[-1])*mean[-1]/np.exp(ls[-1]))
                scores.append((sum(density),sum(density[:-1])+log_sign));gs.append(cmd[-1])
                obs,r,done,_=e.step(cmd);hit=bool(e._check_success())
                if hit or done:break
            rows.append(dict(episode=episode,success=int(hit),length=t+1,raw=float(np.mean(scores,axis=0)[0]),effect=float(np.mean(scores,axis=0)[1]),within_sign=any(np.ptp(vals)>.1 for s in (-1,1) if len(vals:=np.asarray(gs)[np.asarray(gs)*s>0])>1)))
            print(seed,episode+1,'successes',sum(r['success'] for r in rows),flush=True)
    e.close()
    with (ROOT/f'rollouts_{seed}.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':
    import sys
    torch.set_num_threads(1)
    if sys.argv[1]=='train':train()
    elif sys.argv[1]=='alias':alias()
    else:collect(int(sys.argv[2]),int(sys.argv[3]))

