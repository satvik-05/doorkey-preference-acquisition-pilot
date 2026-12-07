"""Evaluate the three sealed checkpoints and run the prespecified analysis once."""
from hashlib import sha256
import json
import multiprocessing as mp
from pathlib import Path
import subprocess
import sys

from filelock import FileLock
import numpy as np

from calibrate import LIFT, OUT, atomic_json, checkpoint, environment, pilot
from record_episode import record
from seal_calibration import seal

EVALUATION = LIFT / 'replication_evaluation'

def collect(job):
    seed, step, pool, episode = job
    reset_seed = 200000000 + 10000 * (seed - 31001) + 128 * pool + episode
    path = EVALUATION / str(seed) / str(pool) / f'{episode}.npz'
    if path.exists():
        with np.load(path) as saved:
            if saved['reset_seed'].item() != reset_seed:
                raise ValueError(f'Reset seed mismatch in {path}')
        return
    net, center, scale = checkpoint(seed, step)
    record(environment(), net, center, scale, reset_seed, path,
           reset=pilot.reset, inputs=pilot.inputs, params=pilot.params, horizon=pilot.H)

def evaluate():
    if not (OUT / 'decision.json').exists():
        raise SystemExit('Calibration decision pending')
    seal(OUT)
    archive = OUT / 'calibration_archive'
    decision = json.loads((archive / 'decision.json').read_text())
    if decision['status'] != 'qualified':
        print('Feasibility not met; acquisition hypothesis untested on fresh collectors.')
        return
    selected = decision['selected']
    seeds = [row['seed'] for row in selected]
    if seeds != sorted(set(seeds)) or len(seeds) != 3:
        raise ValueError('Expected three distinct selected seeds in ascending order')
    for row in selected:
        path = OUT / f"{row['seed']}-{row['checkpoint']}.pt"
        if sha256(path.read_bytes()).hexdigest() != row['sha256']:
            raise ValueError(f'Checkpoint hash mismatch in {path}')
    EVALUATION.mkdir(exist_ok=True)
    with FileLock(str(EVALUATION / 'evaluation.lock'), timeout=0):
        manifest = EVALUATION / 'selected_seeds.json'
        if manifest.exists() and json.loads(manifest.read_text()) != seeds:
            raise ValueError('Existing evaluation manifest has different collectors')
        atomic_json(manifest, seeds)
        if (EVALUATION / 'final_analysis.json').exists():
            print('Final report already exists')
            return
        jobs = [(row['seed'],row['checkpoint'],pool,episode)
                for row in selected for pool in range(20) for episode in range(128)]
        with mp.get_context('spawn').Pool(4, initializer=pilot.init) as workers:
            for done, _ in enumerate(workers.imap_unordered(collect, jobs, chunksize=4), 1):
                if done % 64 == 0:
                    atomic_json(EVALUATION / 'progress.json', dict(episodes=done, total=len(jobs)))
        subprocess.run([sys.executable, str(Path(__file__).with_name('final_analysis.py')),
                        str(EVALUATION), '--calibration', str(OUT)], check=True)

if __name__ == '__main__':
    evaluate()
