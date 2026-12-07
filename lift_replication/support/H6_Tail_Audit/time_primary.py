"""Benchmark verified single-environment Lift rollouts on four local workers."""
import json
import multiprocessing as mp
from pathlib import Path
import sys
from time import perf_counter
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'H6_V2_Robotics_Lift/paired'))
from phase_replay import block,init,P

if __name__=='__main__':
    files=sorted(P.glob('eval-927-100-0-*.csv'))[:4]
    start=perf_counter()
    with mp.get_context('spawn').Pool(4,initializer=init) as workers:
        batches=workers.map(block,files)
    records=[row for batch in batches for row in batch]
    result=dict(seconds=perf_counter()-start,episodes=len(records),steps=sum(r['length'] for r in records),workers=4)
    (ROOT/'primary_timing.json').write_text(json.dumps(result,indent=2))
    print(result)
