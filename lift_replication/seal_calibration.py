"""Seal the finished calibration log after checking each decision against saved episodes."""
import argparse
import hashlib
import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
from filelock import FileLock
from seed_inventory import check

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def seal(root):
    with FileLock(str(root/'archive.lock')):
        _seal(root)

def _seal(root):
    destination=root/'calibration_archive'
    check(json.loads((root/'seed_inventory.json').read_text()))
    if destination.exists():
        hashes=json.loads((destination/'SHA256.json').read_text())
        for name,value in hashes.items():
            if digest(destination/name)!=value or digest(root/name)!=value:
                raise ValueError(f'Archive mismatch: {name}')
        # Upgrade an archive written by the watcher started before the seed inventory was added.
        if 'seed_inventory.json' not in hashes:
            name='seed_inventory.json'
            shutil.copyfile(root/name,destination/name)
            hashes[name]=digest(destination/name)
            tmp=destination/'SHA256.tmp'
            tmp.write_text(json.dumps(hashes,indent=2))
            tmp.replace(destination/'SHA256.json')
        return
    decision=json.loads((root/'decision.json').read_text())
    log=json.loads((root/'calibration_log.json').read_text())
    selected=[]
    index=0
    for seed in range(31001,31007):
        qualified=False
        for step in (25,50,100,200):
            row=log[index]
            index+=1
            assert (row['seed'],row['checkpoint'])==(seed,step)
            folder=root/str(seed)/str(step)
            if qualified:
                assert row['status']=='untested' and not list(folder.glob('*.npz'))
                continue
            n=row['episodes']
            assert 1<=n<=512 and len(list(folder.glob('*.npz')))==n
            hits=0
            for i in range(n):
                assert hits<=40 and hits+512-i>=21
                with np.load(folder/f'{i}.npz') as z:
                    assert int(z['reset_seed'])==100000000+10000*(seed-31001)+i
                    hit=z['success'].item()
                    assert hit in (0,1)
                    hits+=int(hit)
            assert hits==row['lifts']
            if hits>40:
                assert row['status']=='above'
            elif hits+512-n<21:
                assert row['status']=='below'
            else:
                assert row['status']=='qualified' and n==512
                qualified=True
                selected.append(dict(seed=seed,checkpoint=step,sha256=digest(root/f'{seed}-{step}.pt')))
        if len(selected)==3:
            break
    assert index==len(log) and selected==decision['selected']
    assert decision['status']==('qualified' if len(selected)==3 else 'feasibility stop')
    temp=Path(tempfile.mkdtemp(prefix='sealing_',dir=root))
    try:
        names=['calibration_log.json','decision.json','seed_inventory.json']
        for name in names:
            shutil.copyfile(root/name,temp/name)
        (temp/'SHA256.json').write_text(json.dumps({name:digest(temp/name) for name in names},indent=2))
        temp.rename(destination)
    finally:
        if temp.exists():
            shutil.rmtree(temp)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--wait',action='store_true')
    args=parser.parse_args()
    while args.wait and not (args.root/'decision.json').exists():
        time.sleep(20)
    seal(args.root)


