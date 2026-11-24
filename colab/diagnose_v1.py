"""Read the archived primary run. No fitting, new preference labels, or changes to v1."""
from h6_run import *
import pandas as pd

def fresh_layouts(bank,n):
    e=new_env(); seen=set()
    for l in set(i for split in bank for i in split):
        seen.add(state(e,*reset(e,l))[:-1])
    vals=[]
    for l in range(200000,250000):
        s=state(e,*reset(e,l))[:-1]
        if s not in seen: seen.add(s);vals.append(l)
        if len(vals)==n:break
    e.close()
    if len(vals)!=n:raise RuntimeError('Not enough disjoint start configurations')
    return vals

def probe(net,seed,layouts,reps):
    vals=[]
    for off in range(0,len(layouts)*reps,16):
        indices=list(range(off,min(off+16,len(layouts)*reps)))
        es=[new_env() for _ in indices]
        dk=[reset(e,layouts[i//reps]) for e,i in zip(es,indices)]
        gens=[generator(seed,42,i) for i in indices]
        live=list(range(len(es)));R=np.zeros(len(es))
        while live:
            with torch.no_grad():pr=modelprob(net,[state(es[i],*dk[i]) for i in live])
            nxt=[]
            for i,dist in zip(live,pr):
                a=min(6,int(np.searchsorted(dist.cumsum(),gens[i].random())))
                _,r,end,cut,_=es[i].step(a);R[i]+=r
                if not(end or cut):nxt.append(i)
            live=nxt
        vals.extend(R.tolist())
        for e in es:e.close()
    return vals

def main(src,dst):
    torch.set_num_threads(1);cfg=json.loads((src/'manifest.json').read_text())
    dst.mkdir(exist_ok=True,parents=True)
    if dst.resolve()==src.resolve():raise ValueError('Choose a separate output directory')
    for f,h in zip(['h6_env.py','h6_run.py'],cfg['source']):
        assert hashlib.sha256((Path(__file__).parent/f).read_bytes()).hexdigest()==h,'Source differs from v1; use matching notebook.'
    layouts=fresh_layouts(cfg['bank'],4 if cfg['smoke'] else 64);reps=1 if cfg['smoke'] else 2
    savejson(dst/'probe_design.json',dict(layouts=layouts,reps=reps,versions={k:md.version(k) for k in cfg['versions']},training_versions=cfg['versions']))
    checks=[]; arms=[];examples=[]
    names=['left','right','forward','pickup','drop','toggle','done']
    for seed in cfg['seeds']:
        p=src/f'seed_{seed}';data=readnp(p/'scores.npz');R=data['utility'];k=cfg['labels'];mods=[]
        for q in range(1,5):
            model=Net();file=p/f'ppo_{q}.pt'
            model.load_state_dict(torch.load(file,map_location='cpu',weights_only=True)['model']);model.eval();mods.append(model)
            cache=dst/f'probe_{seed}_{q}.npz';h=hashlib.sha256(file.read_bytes()).hexdigest()
            if cache.exists():
                saved=readnp(cache);assert str(saved['sha'])==h and list(saved['layouts'])==layouts
                ret=saved['returns']
            else:
                ret=np.array(probe(model,seed,layouts,reps));npz(cache,returns=ret,sha=h,layouts=layouts)
            c=np.unique(ret,return_counts=True)[1];n=len(ret)
            checks.append(dict(seed=seed,checkpoint=q*25,successes=int((ret>0).sum()),episodes=n,
                projected_uniform_nonties=round(float(k*(1-c@(c-1)/(n*(n-1)))),2)))
            info(checks[-1])
        results=json.loads((p/'result.json').read_text());ev=p/'evaluation.npz'
        perf=readnp(ev)['r'].mean(axis=1) if ev.exists() else None
        # Existing library picks index 0 for all-zero weights by deterministic argmax.
        for a,z in results['arms'].items():
            base=float(perf[0]) if perf is not None else None
            arms.append(dict(seed=seed,arm=a,pool_successes=int((R>0).sum()),nonties=z['nonties'],
                default_return=base,observed=z.get('native_return'),gain_over_no_labels=z['native_return']-base if base is not None else None,
                retrospective_best_library_headroom=float(perf.max()-base) if base is not None else None))
        # Fixed random replay transitions, NOT maxima over the entire dataset.
        shards=sorted(p.glob('replay_*.npz')); rng=generator(seed,55)
        for file in rng.choice(shards,size=min(4,len(shards)),replace=False):
            sh=readnp(file);n=sh['length'];starts=np.r_[0,np.cumsum(n+1)[:-1]]
            for _ in range(12):
                j=int(rng.integers(len(n)));t=int(rng.integers(n[j]));s=sh['s'][starts[j]+t];cs=classes(s)
                ids=np.where(cs==6)[0]
                if len(ids)<2:continue
                # Replay prefix in native simulator and verify equivalence by cloning.
                e=new_env();dk=reset(e,int(sh['layout'][j]));a0=sum(n[:j])
                for act in sh['a'][a0:a0+t]:e.step(int(act))
                assert tuple(s)==state(e,*dk);check_classes(e,*dk);e.close()
                with torch.no_grad():u,v=[modelprob(m,[s])[0,ids] for m in (mods[1],mods[3])]
                for act,pe,pf in zip(ids,u/u.sum(),v/v.sum()):
                    examples.append(dict(seed=seed,shard=file.name,episode_in_shard=j,step=t,state=s.tolist(),command=names[act],
                        early_class_mass=u.sum(),late_class_mass=v.sum(),early_share=pe,late_share=pf))
    for name,rows in [('checkpoint_coverage',checks),('no_label_baseline',arms),('verified_command_splits',examples)]:
        pd.DataFrame(rows).to_csv(dst/(name+'.csv'),index=False)
if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]))
