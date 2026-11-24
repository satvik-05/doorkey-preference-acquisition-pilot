"""Read preference-trained actors, decide on coverage only; conditional fixed continuation."""
from repair_v2 import digest
from repair_ppo import blocks
from diagnose_v1 import probe,fresh_layouts
from h6_run import *

def choose(rows):
    for q in (2,3,4):
        r=[v['expected_non_ties'] for v in rows if v['quarter']==q]
        if r and np.median(r)>=16:return q
    return None

def run_probe(v1,v2,out):
    torch.set_num_threads(1)
    m=json.loads((v1/'manifest.json').read_text());design=json.loads((v2/'design.json').read_text())
    if design['source_manifest']!=digest(v1/'manifest.json'):raise ValueError('Mismatch between pilot archives')
    gate=json.loads((v2/'decision.json').read_text())
    if not m['smoke'] and not gate['calibration_pass']:raise ValueError('Missing positive calibration; revisit v2 first')
    seeds=m['seeds'];tiny=m['smoke']; original=m['bank']
    used=json.loads((v2/'layout_ids.json').read_text())
    layouts=fresh_layouts(original+[used['coverage'],used['validation']],4 if tiny else 64)
    quarter_steps=m['collector_steps']//4
    here=Path(__file__).parent
    scripts=['h6_env.py','h6_run.py','repair_v2.py','repair_ppo.py','diagnose_v1.py','preference_collector_probe.py']
    hashes=[digest(here/f) for f in scripts]
    if hashes[:2]!=m['source'] or hashes[2:5]!=design['code']:raise ValueError('Archived implementation mismatch')
    inputs={(s,q):v2/f'seed_{s}'/'preference'/f'ppo_{q}.pt' for s in seeds for q in (2,3,4)}
    record=dict(layouts=layouts,seeds=seeds,step_unit=quarter_steps,checkpoints={str(k):digest(v) for k,v in inputs.items()},
                reward=digest(v2/'calibration_reward.npz'),script_hashes=hashes,versions={p:md.version(p) for p in m['versions']},
                repetitions=1 if tiny else 2,threshold=16,extra_quarters_if_only_final_passes=1)
    if out.resolve() in (v1.resolve(),v2.resolve()):raise ValueError('Choose separate output folder')
    out.mkdir(parents=True,exist_ok=True);mp=out/'design.json'
    if mp.exists() and json.loads(mp.read_text())!=record:raise RuntimeError('Incompatible existing output; use another folder')
    savejson(mp,record);rows=[]
    for seed in seeds:
        for q in (2,3,4):
            cached=out/f'probe_{seed}_{q}.npz'
            if not cached.exists():
                model=Net();model.load_state_dict(torch.load(inputs[seed,q],map_location='cpu',weights_only=True)['model'])
                npz(cached,r=probe(model.eval(),seed,layouts,record['repetitions']))
            r=readnp(cached)['r'];n=len(r);counts=np.unique(r,return_counts=True)[1]
            value=float(128*(1-counts@(counts-1)/(n*(n-1))))
            rows.append(dict(seed=seed,quarter=q,steps=q*quarter_steps,successes=int(sum(r>0)),episodes=n,expected_non_ties=value))
            info(rows[-1])
    savejson(out/'coverage.json',rows);q=choose(rows)
    result=dict(status='STOP: insufficient coverage',collector_steps=None,scorer_steps=None,checkpoint_pairs={},
                medians={str(k*quarter_steps):float(np.median([r['expected_non_ties'] for r in rows if r['quarter']==k])) for k in (2,3,4)})
    if q is not None:
        result.update(status='Candidate pair ready; verify actual replay coverage before preference fitting.',
                      collector_steps=q*quarter_steps,scorer_steps=(5 if q==4 else 4)*quarter_steps)
        w=readnp(v2/'calibration_reward.npz')['w']
        @lru_cache(maxsize=40000)
        def learned(s,ns):return float(feature_sum([s,ns])@w)
        for seed in seeds:
            late=inputs[seed,4]
            if q==4:
                dest=out/f'seed_{seed}';dest.mkdir(exist_ok=True)
                blocks(seed,original[0],dest,tiny,[4],initial=late,reward=learned)
                late=dest/'ppo_5.pt'
            result['checkpoint_pairs'][str(seed)]=dict(collector=str(inputs[seed,q]),scorer=str(late),scorer_sha=digest(late))
    savejson(out/'decision.json',result);info(result)
if __name__=='__main__':run_probe(*(Path(x) for x in sys.argv[1:]))
