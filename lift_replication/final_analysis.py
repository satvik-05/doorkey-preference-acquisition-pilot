"""Single final analysis. Supply a directory containing the frozen seed manifest and episodes."""
from pathlib import Path
import argparse
import json
import numpy as np
from scipy.stats import t
from exact import counts

def difference_interval(means,variances):
    total=variances.sum()
    if total==0:
        return None
    df=19*total**2/(variances**2).sum()
    half=t.ppf(.975,df)*np.sqrt(total)/len(means)
    return [means.mean()-half,means.mean()+half]

def ratio_summary(value,draws):
    missing=np.mean(~np.isfinite(draws))
    return dict(estimate=float(value) if np.isfinite(value) else None,
                undefined_fraction=missing,interval=None if missing else np.quantile(draws,[.025,.975]).tolist())

def summarize(values):
    # Dimensions: three ascending training seeds, twenty pools, [full, uniform].
    assert values.shape==(3,20,2) and np.isfinite(values).all()
    rng=np.random.default_rng(311020)
    d=values[:,:,1]-values[:,:,0]
    means=d.mean(axis=1)
    variances=d.var(axis=1,ddof=1)/20
    ratios=[]; draws=[]; rows=[]
    for i,pairs in enumerate(values):
        sums=pairs.sum(axis=0)
        b=pairs[rng.integers(0,20,(20000,20))].sum(axis=1)
        with np.errstate(invalid='ignore',divide='ignore'):
            ratios.append(sums[0]/sums[1])
            draws.append(b[:,0]/b[:,1])
        rows.append(dict(difference=means[i],interval=difference_interval(means[i:i+1],variances[i:i+1]),
                         ratio=ratio_summary(ratios[-1],draws[-1])))
    return dict(by_collector=rows,difference=means.mean(),interval=difference_interval(means,variances),
                ratio=ratio_summary(np.mean(ratios),np.mean(draws,axis=0)))

def analyze(root):
    seeds=json.loads((root/'selected_seeds.json').read_text())
    assert len(seeds)==3 and sorted(set(seeds))==seeds and set(seeds)<=set(range(31001,31007))
    files=[(seed,p,[root/str(seed)/str(p)/f'{j}.npz' for j in range(128)]) for seed in seeds for p in range(20)]
    if not all(f.is_file() for _,_,group in files for f in group):
        raise ValueError('Incomplete evaluation')
    values=[]; phase=[]
    for seed,p,group in files:
        scores=[]; y=[]
        for j,path in enumerate(group):
            with np.load(path) as z:
                assert z['reset_seed']==200000000+10000*(seed-31001)+128*p+j
                lp=z['log_density']
                assert lp.ndim==2 and lp.shape[1]==7 and 1<=len(lp)<=150 and np.isfinite(lp).all()
                assert z['success'].item() in (0,1)
                scores.append(lp.sum(axis=1)); y.append(bool(z['success']))
        y=np.array(y); full=np.array([a.mean() for a in scores])
        mixed=counts(full,y,16)[1]
        values.append([mixed,counts(None,y,16)[1]])
        # Same 128 paired assignments per pool as the exploratory phase audit.
        gain=np.zeros(2)
        if y.any():
            rng=np.random.default_rng([14402,p])
            lengths=np.array([len(a) for a in scores])
            for _ in range(128):
                l=rng.choice(lengths[y],len(y))
                for i in range(2):
                    s=[v.mean() if hit else (v[:n] if i==0 else v[-n:]).mean() for v,n,hit in zip(scores,l,y)]
                    gain[i]+=counts(np.array(s),y,16)[1]-mixed
        phase.append((gain/128).tolist())
    result=summarize(np.array(values).reshape(3,20,2))
    result.update(seeds=seeds,full_uniform_by_pool=values,first_last_minus_full_by_pool=phase)
    return result

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('directory',type=Path)
    ap.add_argument('--calibration',type=Path,required=True)
    args=ap.parse_args()
    from seal_calibration import seal
    archive=args.calibration/'calibration_archive'
    if not (archive/'SHA256.json').is_file():
        raise SystemExit('Calibration archive pending')
    seal(args.calibration)
    decision=json.loads((archive/'decision.json').read_text())
    if decision['status']!='qualified' or len(decision['selected'])!=3:
        raise SystemExit('Calibration feasibility gate failed')
    root=args.directory
    if json.loads((root/'selected_seeds.json').read_text())!=[s['seed'] for s in decision['selected']]:
        raise SystemExit('Selected seeds differ from sealed calibration')
    output=root/'final_analysis.json'
    if output.exists():
        raise SystemExit('Final report already exists')
    result=analyze(root)
    with output.open('x') as f:
        json.dump(result,f,allow_nan=False,indent=2)

