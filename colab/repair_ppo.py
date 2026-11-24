"""PPO continuation and fresh policy calibration, matching the v1 optimizer."""
from h6_run import *

def blocks(seed,bank,path,smoke,quarters,initial=None,reward=None):
    torch.manual_seed(seed); model=Net(); opt=torch.optim.Adam(model.parameters(),lr=.0003)
    snapshots=[]; ne=4; horizon=8 if smoke else 250; batches=1 if smoke else 25
    if initial is not None:
        d=torch.load(initial,map_location='cpu',weights_only=True);model.load_state_dict(d['model']);opt.load_state_dict(d['opt'])
    for quarter in quarters:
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
                        before=state(e,*dk[i]) if reward is not None else None
                        _,r,term,cut,_=e.step(int(ac[i]))
                        signal=r if reward is None else reward(before,state(e,*dk[i]))
                        rewards.append(signal);live.append(not(term or cut))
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
    return model.eval()
