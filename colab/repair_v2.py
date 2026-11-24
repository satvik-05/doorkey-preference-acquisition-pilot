"""Fixed-schedule collector and downstream measurement readiness tests; no H6 contrast."""
from repair_ppo import blocks
from diagnose_v1 import probe, fresh_layouts
from h6_run import *

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def diagnostic(src,dst):
    torch.set_num_threads(1)
    cfg=json.loads((src/'manifest.json').read_text()); tiny=cfg['smoke']; seeds=cfg['seeds'];bank=cfg['bank']
    if not tiny and (seeds!=[103,211,307] or cfg['collector_steps']!=100000):raise ValueError("Expected the archived v1 pilot")
    if dst.resolve()==src.resolve() or src.resolve() in dst.resolve().parents:raise ValueError("Output must be outside v1")
    dst.mkdir(parents=True,exist_ok=True)
    files=[src/f'seed_{s}'/'ppo_4.pt' for s in seeds]
    here=Path(__file__).parent
    assert [digest(here/f) for f in ('h6_env.py','h6_run.py')]==cfg['source'],'v1 source mismatch'
    design=dict(source_manifest=digest(src/'manifest.json'),initial_weights_and_optimizers=list(map(digest,files)),
                code=[digest(here/f) for f in ('repair_v2.py','repair_ppo.py','diagnose_v1.py')],tiny=tiny,
                versions={p:md.version(p) for p in cfg['versions']},seeds=seeds)
    mp=dst/'design.json'
    if mp.exists() and json.loads(mp.read_text())!=design:raise ValueError("Existing run configuration differs; choose a new sibling folder.")
    savejson(mp,design)
    # First set matches the prior diagnostic; calibration eval configurations are new, disjoint.
    m=4 if tiny else 64
    layouts=fresh_layouts(bank,2*m);coverage_layouts,eval_layouts=layouts[:m],layouts[m:]
    coverage=[];savejson(dst/'layout_ids.json',dict(coverage=coverage_layouts,validation=eval_layouts))
    for seed,init in zip(seeds,files):
        p=dst/f'seed_{seed}'/'collector';p.mkdir(parents=True,exist_ok=True)
        blocks(seed,bank[0],p,tiny,range(4,8),initial=init)
        for q in (6,8):
            cache=p/f'coverage_{q}.npz'
            if not cache.exists():
                net=Net();net.load_state_dict(torch.load(p/f'ppo_{q}.pt',map_location='cpu',weights_only=True)['model'])
                npz(cache,r=probe(net.eval(),seed,coverage_layouts,1 if tiny else 2))
            r=readnp(cache)['r'];n=len(r);c=np.unique(r,return_counts=True)[1]
            v=float(128*(1-c@(c-1)/(n*(n-1))))
            coverage.append(dict(seed=seed,steps=q*(32 if tiny else 25000),successes=int(sum(r>0)),episodes=n,expected_nonties=v))
            info(coverage[-1])
    savejson(dst/'coverage.json',coverage)
    eligible=[t for t in sorted({row['steps'] for row in coverage}) if np.median([row['expected_nonties'] for row in coverage if row['steps']==t])>=16]
    # Predeclared measurement calibration: a separate positive-control pool, never used as H6 replay.
    # Build complete native episodes from a mixture of scripted & random controllers on development layouts.
    p=dst/'calibration_pool.npz'
    if not p.exists():
        e=new_env();fs=[];rs=[];n=32 if tiny else 2048;rng=generator(721,2)
        for i in range(n):
            dk=reset(e,rng.choice(bank[2]))
            if i%2:
                f,r=rollout(e,dk,int(rng.integers(len(CONTROLLERS))),rng)
            else:
                ss=[state(e,*dk)];r=0
                while True:
                    _,v,end,cut,_=e.step(int(rng.integers(7)));ss.append(state(e,*dk));r+=v
                    if end or cut:break
                f=feature_sum(ss)
            fs.append(f);rs.append(r)
        e.close();ids=rng.permutation(n).reshape(-1,2);npz(p,phi=np.array(fs),r=rs,ids=ids)
    d=readnp(p);i,j=d['ids'].T;scale=np.maximum(d['phi'].std(0),1);y=(1+np.sign(d['r'][i]-d['r'][j]))/2
    w=fit((d['phi'][i]-d['phi'][j])/scale,y)/scale
    npz(dst/'calibration_reward.npz',w=w,nonties=np.count_nonzero(y!=.5))
    # feature_sum is additive over transitions. Cache physical feature evaluation for speed.
    @lru_cache(maxsize=40000)
    def learned(s,ns):return float(feature_sum([s,ns])@w)
    measures=[]
    for seed in seeds:
        values={}
        for name,fn in [('zero',lambda s,ns:0.),('native',None),('preference',learned)]:
            p=dst/f'seed_{seed}'/name;p.mkdir(parents=True,exist_ok=True)
            net=blocks(seed,bank[0],p,tiny,range(4),reward=fn)
            cache=p/'validation.npz'
            if not cache.exists():npz(cache,r=probe(net,seed,eval_layouts,1 if tiny else 2))
            r=readnp(cache)['r'];values[name]=float(r.mean())
        measures.append(dict(seed=seed,**values,native_gain=values['native']-values['zero'],preference_gain=values['preference']-values['zero']))
        info(measures[-1]);savejson(dst/'calibration.json',measures)
    # Development gates only; never drop failed seeds. Do not choose schedule by treatment effect.
    valid=all(float(np.mean([v[key] for v in measures]))>=.05 for key in ['native_gain','preference_gain'])
    result=dict(coverage_pass=bool(eligible),earliest_eligible_steps=eligible[0] if eligible else None,
        calibration_pass=bool(valid),calibration_labels=len(y),calibration_non_tied=int(sum(y!=.5)),
        decision=('Prepare a separate frozen pilot; recheck coverage in actual replay before fitting.' if eligible and valid else
                  'Stop before H6 replay. Review failed collector or measurement gates.'))
    if eligible and eligible[0]==coverage[-1]['steps']:result['later_checkpoint_needed']=True
    savejson(dst/'decision.json',result);info(result)
if __name__=='__main__':diagnostic(Path(sys.argv[1]),Path(sys.argv[2]))
