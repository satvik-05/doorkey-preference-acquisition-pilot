"""Planning sensitivity for paired pool contrasts. All spreads are scenarios."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t

def main():
    root = Path(__file__).resolve().parent
    d = pd.read_csv(root / "lift.csv").pivot_table(index="pool", columns="method", values="strict_pairs")
    print((d.first_duration-d.full).describe())
    rng = np.random.default_rng(2763)
    rows = []
    simulations = 20000
    for pools in (10, 20, 30):
        for center in (0.125, 0.25):
            for pool_sd in (0.125, 0.25, 0.50):
                for collector_sd in (0, 0.125, 0.25):
                    # Normal random effects; exact sampling distributions of normal sample means and variances.
                    effects = rng.normal(center, collector_sd, (simulations, 3))
                    means = effects + rng.normal(0, pool_sd / np.sqrt(pools), effects.shape)
                    sample_sd = pool_sd * np.sqrt(rng.chisquare(pools-1, effects.shape)/(pools-1))
                    half = t.ppf(.975,pools-1)*sample_sd/np.sqrt(pools)
                    rows.append((pools,center,pool_sd,collector_sd,np.median(half),np.mean(((means-half)>0).all(axis=1))))
    out = pd.DataFrame(rows,columns=['pools','center','pool_sd','collector_sd','median_95_halfwidth','all_three_lower_above_zero'])
    out.to_csv(root/'phase_precision.csv',index=False)
    print(out.query("pools==30 and center==0.25 and pool_sd==0.5").to_string(index=False))
if __name__=='__main__':
    main()
