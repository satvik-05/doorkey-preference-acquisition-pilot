"""Validate scheduled reset seeds against archived Lift reset seeds and stream initializers."""
import csv
from pathlib import Path
import sys

def audit(root):
    cal=[100000000+10000*i+j for i in range(6) for j in range(512)]
    ev=[200000000+10000*i+j for i in range(6) for j in range(2560)]
    old={190,697,727,814,927}
    old.update(int(p.stem.split('_')[-1]) for p in root.glob('rollouts_*.csv'))
    files=list((root/'paired').glob('dev-*.csv'))+list((root/'paired').glob('eval-*.csv'))
    assert files
    for f in files:
        with f.open() as fp:
            old.update(int(r['reset_seed']) for r in csv.DictReader(fp))
    assert len(set(cal+ev))==len(cal)+len(ev)
    assert set(cal+ev).isdisjoint(old|set(range(31001,31007)))
    print(len(cal),'calibration;',len(ev),'candidate evaluation;',len(old),'archived reset/initializer values; no overlap')
if __name__=='__main__':audit(Path(sys.argv[1]))
