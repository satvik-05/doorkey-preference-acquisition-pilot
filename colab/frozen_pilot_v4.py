"""Whole-episode A/B/C/D development pilot after the preference-collector coverage probe."""
from h6_run import *
from repair_ppo import blocks
from repair_v2 import digest
from diagnose_v1 import probe

def coverage_gate(per_seed,k):
    return bool(np.median([v['expected_uniform'] for v in per_seed])>=k/8 and
                np.median([v['uniform_non_ties'] for v in per_seed])>=k/8)

def pilot(src,v2,v3,out):
    torch.set_num_threads(1); m=json.loads((src/'manifest.json').read_text())
    v=json.loads((v3/'decision.json').read_text());design=json.loads((v3/'design.json').read_text())
    repair=json.loads((v2/'design.json').read_text()); tiny=m['smoke']
    if repair['source_manifest']!=digest(src/'manifest.json'):raise ValueError('Mismatched v1/v2 archives')
    if not tiny and (v['collector_steps'],v['scorer_steps'])!=(50000,100000):raise ValueError('Requires locked 50k / 100k pair')
    seeds=m['seeds'];n=m['episodes'];k=m['labels'];bank=m['bank'];here=Path(__file__).parent
    names=['h6_env.py','h6_run.py','repair_v2.py','repair_ppo.py','diagnose_v1.py','preference_collector_probe.py']
    hashes=[digest(here/f) for f in names]
    assert hashes==design['script_hashes'] and design['seeds']==seeds
    files={}
    for s in seeds:
        for q in (2,4):
            path=v2/f'seed_{s}'/'preference'/f'ppo_{q}.pt'
            if digest(path)!=design['checkpoints'][str((s,q))]:raise ValueError('Checkpoint hash mismatch')
            files[s,q]=path
        if not tiny:assert v['checkpoint_pairs'][str(s)]['scorer_sha']==digest(files[s,4])
    if any(out.resolve()==x.resolve() or x.resolve() in out.resolve().parents for x in [src,v2,v3]):raise ValueError('Separate output folder required')
    out.mkdir(parents=True,exist_ok=True);meta=dict(archive=digest(src/'manifest.json'),probe=digest(v3/'design.json'),
        decision=digest(v3/'decision.json'),code=digest(Path(__file__)),versions={p:md.version(p) for p in m['versions']},
        replay_rng_offset=41000,eligible_episodes=n,labels=k,seeds=seeds,training_steps=m['collector_steps'])
    mp=out/'manifest.json'
    if mp.exists() and json.loads(mp.read_text())!=meta:raise RuntimeError('Incompatible prior cache')
    savejson(mp,meta);coverage=[];packed=[]
    for s in seeds:
        p=out/f'seed_{s}';p.mkdir(exist_ok=True)
        nets=[]
        for q in (2,4):
            net=Net();net.load_state_dict(torch.load(files[s,q],map_location='cpu',weights_only=True)['model'])
            nets.append(net.eval())
        shards=replay(s+41000,bank[1],p,nets[0],n)
        cache=p/'scores.npz'
        if not cache.exists():npz(cache,**scores(shards,*nets))
        d=readnp(cache);R=d['utility'];sc=d['score'];assert len(R)==n
        gen=generator(s,41000,3);args=(k,gen.random(n),gen.exponential(size=n),gen.random(n))
        pairs={a:acquire(val,*args) for a,val in zip('ABCD',[sc[:,0],sc[:,1],sc[:,2],None])}
        assert np.array_equal(acquire(sc[:,3],*args),pairs['C'])
        count=np.unique(R,return_counts=True)[1];i,j=pairs['D'].T
        cov=dict(seed=s,successes=int(sum(R>0)),episodes=n,expected_uniform=float(k*(1-count@(count-1)/(n*(n-1)))),
            uniform_non_ties=int(sum(R[i]!=R[j])),replacement=1-len(np.intersect1d(pairs['A'],pairs['B']))/(2*k),
            weighted_tv=float(np.average(d['tv'],weights=d['length'])))
        coverage.append(cov);packed.append((d,pairs));info(cov)
        for a,ij in pairs.items():
            i,j=ij.T;npz(p/f'queries_{a}.npz',ids=ij,y=(1+np.sign(R[i]-R[j]))/2)
    savejson(out/'coverage.json',coverage)
    if not coverage_gate(coverage,k):
        savejson(out/'decision.json',dict(status='STOP: actual coverage insufficient; no fitting or PPO',coverage_pass=False));return
    rows=[];deltas=[]
    for u,(s,(d,pairs)) in enumerate(zip(seeds,packed)):
        p=out/f'seed_{s}';F=d['phi'];scale=np.maximum(F.std(0),1.0)
        dx,dy=panel(s+41000,bank[3]);mask=dy!=0
        # New matched PPO initialization for all arms, including zero-label baseline.
        for a in ['zero','A','B','C','D']:
            ward=p/a;ward.mkdir(exist_ok=True)
            if a=='zero':w=np.zeros(F.shape[1]);nt=None
            else:
                pair=readnp(p/f'queries_{a}.npz');i,j=pair['ids'].T;y=pair['y']
                nt=int(sum(y!=.5));w=fit((F[i]-F[j])/scale,y)/scale
            npz(ward/'reward.npz',w=w)
            @lru_cache(maxsize=40000)
            def learned(st,ns):return float(feature_sum([st,ns])@w)
            actor=blocks(s+41000,bank[0],ward,tiny,range(4),reward=learned)
            cache=ward/'evaluation.npz'
            if not cache.exists():npz(cache,r=probe(actor,s+41000,bank[4+u],1))
            ret=readnp(cache)['r'];z=(dx[mask]@w)*dy[mask]
            row=dict(seed=s,arm=a,non_ties=nt,native_return=float(ret.mean()),success=float(np.mean(ret>0)),
                panel_n=int(sum(mask)),decision_accuracy=float(np.mean((z>1e-10)+.5*(abs(z)<=1e-10))) if len(z) else None)
            rows.append(row);info(row);savejson(out/'arms.json',rows)
        ret={row['arm']:row['native_return'] for row in rows if row['seed']==s}
        deltas.append(dict(seed=s,B_minus_A=ret['B']-ret['A'],D_minus_zero=ret['D']-ret['zero']))
    savejson(out/'decision.json',dict(status='Completed three-seed development comparison' if not tiny else 'Smoke run complete',
      coverage_pass=True,paired=deltas,mean_B_minus_A=float(np.mean([r['B_minus_A'] for r in deltas])),
      mean_D_minus_zero=float(np.mean([r['D_minus_zero'] for r in deltas])),interpretation='Descriptive, not confirmatory.'))
if __name__=='__main__':pilot(*(Path(x) for x in sys.argv[1:]))
