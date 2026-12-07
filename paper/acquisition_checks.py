"""Post hoc fixed-pool acquisition checks for the DoorKey manuscript."""
from pathlib import Path
import numpy as np
import pandas as pd

base = Path(__file__).resolve().parent
results = base.parent / 'results'
K = 128
DRAWS = 2000

def segment_panel(folder, rng):
    rows = []
    for path in sorted(folder.glob('rollout_*.npz')):
        with np.load(path) as archive:
            logs = archive['logp']
            offset = 0
            for length, utility in zip(archive['length'], archive['utility']):
                if length >= 20:
                    start = rng.integers(length-19)
                    score = logs[offset+start:offset+start+20].mean(axis=0)
                    rows.append([utility if start+20 == length else 0., *score])
                offset += length
            assert offset == len(logs)
    return np.array(rows)

def audit(name, panel, modes, rng):
    utility = panel[:,0]
    n = len(utility)
    stats = []
    for _ in range(DRAWS):
        tie, race, pair = rng.random(n), rng.exponential(size=n), rng.random(n)
        selected = {}
        for arm, col in modes.items():
            rank = np.ones(n)
            if col:
                order = np.lexsort((tie,-np.round(panel[:,col],12)))
                rank[order] = np.arange(1,n+1)
            keys = race*rank
            ids = np.argpartition(keys,2*K-1)[:2*K]
            selected[arm] = ids[np.argsort(pair[ids])].reshape(-1,2)
        row = {}
        for arm, ids in selected.items():
            x,y = utility[ids].T
            revealing = (x>0)!=(y>0)
            row[arm+'_pairs'] = revealing.sum()
            row[arm+'_hit'] = float(revealing.any())
        first = selected['B'].ravel()
        for arm in modes:
            if arm!='B':
                row[arm+'_churn_vs_B'] = 1-np.isin(first,selected[arm]).mean()
        stats.append(row)
    means=pd.DataFrame(stats).mean().to_dict()
    return dict(pool=name,n=n,positive=int(sum(utility>0)),**means)

def main():
    compact = base/'segment_inputs.npz'
    if not compact.exists():
        panels={}
        for seed in (103,211,307):
            for rep in (0,1):
                folder=results/f'on_policy_doorkey_full/seed_{seed}/pool_{rep}'
                assert len(list(folder.glob('rollout_*.npz')))==32
                panels[f'{seed}_{rep}']=segment_panel(folder,np.random.default_rng([20261128,seed,rep]))
        np.savez_compressed(compact,**panels)
    with np.load(compact) as panels:
        records=[audit(key,panels[key],dict(A=1,B=2,effect=3,uniform=0),np.random.default_rng([871,j]))
                 for j,key in enumerate(sorted(panels.files))]
    pd.DataFrame(records).to_csv(base/'segment_screen.csv',index=False)
    with np.load(results/'uniform_replication/episode_inputs.npz') as pools:
        records=[audit(str(i),pools[str(i)][:,1:],dict(A=1,B=2,uniform=0),np.random.default_rng([977,i]))
                 for i in range(800,824)]
    pd.DataFrame(records).to_csv(base/'repeat_draws.csv',index=False)
if __name__=='__main__':
    main()

