"""Self-contained verification of scheduled reset ranges and archived pilot seed values."""
import argparse
import csv
import json
import os
from pathlib import Path

def inventory(lift):
    old={190,697,727,814,927}
    old.update(int(p.stem.split('_')[-1]) for p in lift.glob('rollouts_*.csv'))
    files=list((lift/'paired').glob('dev-*.csv'))+list((lift/'paired').glob('eval-*.csv'))
    assert files
    for f in files:
        with f.open() as fp:
            old.update(int(row['reset_seed']) for row in csv.DictReader(fp))
    return dict(bounds='inclusive', calibration_reused_across_checkpoints=True,
                archived_reset_or_initializer_values=sorted(old),unknown='Offline demonstration-generation seeds',
                attempts=[dict(training_seed=31001+i,calibration=[100000000+i*10000,100000511+i*10000],
                               evaluation=[200000000+i*10000,200002559+i*10000]) for i in range(6)])

def check(data):
    used=set(data['archived_reset_or_initializer_values'])|{a['training_seed'] for a in data['attempts']}
    for a in data['attempts']:
        for key,size in [('calibration',512),('evaluation',2560)]:
            lo,hi=a[key]
            assert hi-lo+1==size and used.isdisjoint(range(lo,hi+1))
            used.update(range(lo,hi+1))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('file',type=Path)
    p.add_argument('--from-pilot',type=Path)
    args=p.parse_args()
    if args.from_pilot:
        data=inventory(args.from_pilot)
        check(data)
        tmp=args.file.with_suffix('.tmp')
        tmp.write_text(json.dumps(data,indent=2))
        os.replace(tmp,args.file)
    check(json.loads(args.file.read_text()))
