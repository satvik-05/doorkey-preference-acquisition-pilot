"""Resumable calibration only. Run from the project workspace using the Lift dependencies."""
import csv
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
from functools import lru_cache
import numpy as np
import torch
from filelock import FileLock
from record_episode import record
from seed_audit import audit
from seal_calibration import seal

ROOT=Path(__file__).resolve().parents[2]
LIFT=ROOT/'H6_V2_Robotics_Lift'
OUT=LIFT/'replication_calibration'
sys.path.insert(0,str(LIFT/'paired'))
import run as pilot

def atomic_json(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2))
    os.replace(tmp,path)

@lru_cache(maxsize=1)
def environment():
    return pilot.new(697)

@lru_cache(maxsize=1)
def checkpoint(seed,step):
    w=torch.load(OUT/f'{seed}-{step}.pt',weights_only=True)
    net=pilot.model(len(w['center']))
    net.load_state_dict(w['net'])
    return net.eval(),w['center'].numpy(),w['scale'].numpy()

def episode(job):
    seed,step,i=job
    path=OUT/str(seed)/str(step)/f'{i}.npz'
    reset_seed=100000000+10000*(seed-31001)+i
    if not path.exists():
        net,center,scale=checkpoint(seed,step)
        record(environment(),net,center,scale,reset_seed,path,reset=pilot.reset,
               inputs=pilot.inputs,params=pilot.params,horizon=pilot.H)
    with np.load(path) as z:
        assert int(z['reset_seed'])==reset_seed
        return int(z['success'])

def main():
    audit(LIFT)
    pilot.init()
    pilot.P=OUT
    pilot.CHECKS=(25,50,100,200)
    selected=[]
    log=[]
    with mp.get_context('spawn').Pool(4,initializer=pilot.init) as pool:
        for seed in range(31001,31007):
            marker=OUT/f'{seed}-trained.json'
            if not marker.exists():
                pilot.FAMILIES=(seed,)
                pilot.train()
                atomic_json(marker,{s:hashlib.sha256((OUT/f'{seed}-{s}.pt').read_bytes()).hexdigest() for s in pilot.CHECKS})
            for step in pilot.CHECKS:
                weight=OUT/f'{seed}-{step}.pt'
                digest=hashlib.sha256(weight.read_bytes()).hexdigest()
                assert digest==json.loads(marker.read_text())[str(step)]
                n=hits=0
                while n<512 and hits<=40 and hits+512-n>=21:
                    size=min(16,512-n,41-hits,492-(n-hits))
                    hits+=sum(pool.map(episode,[(seed,step,i) for i in range(n,n+size)]))
                    n+=size
                    atomic_json(OUT/'progress.json',dict(seed=seed,checkpoint=step,episodes=n,lifts=hits))
                qualifies=n==512 and 21<=hits<=40
                log.append(dict(seed=seed,checkpoint=step,episodes=n,lifts=hits,
                                status='qualified' if qualifies else ('above' if hits>40 else 'below')))
                if qualifies:
                    selected.append(dict(seed=seed,checkpoint=step,sha256=digest))
                    log.extend(dict(seed=seed,checkpoint=s,status='untested') for s in pilot.CHECKS if s>step)
                atomic_json(OUT/'calibration_log.json',log)
                if qualifies:break
            if len(selected)==3:break
    atomic_json(OUT/'decision.json',dict(status='qualified' if len(selected)==3 else 'feasibility stop',selected=selected))
if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    with FileLock(str(OUT/'calibration.lock'),timeout=0):
        if not (OUT/'decision.json').exists():main()
        seal(OUT)

