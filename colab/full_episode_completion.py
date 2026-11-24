"""96 shared and 32 selector-specific full-episode DoorKey preferences."""
import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from diagnose_v1 import probe
from h6_env import feature_sum
from h6_run import fit, generator, npz, readnp, savejson
from query_audit_v6 import paired
from repair_ppo import blocks


SEEDS = [103, 211, 307]
ARMS = ["A", "B", "uniform"]
OFFSETS = [101000, 201000, 301000]
DRAW_KEY = 9632


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sampling_keys(rng, size):
    return rng.random(size), rng.exponential(size=size), rng.random(size)


def build_queries(src, output, seed):
    archive = readnp(src / f"seed_{seed}" / "scores.npz")
    utility, scores, features = (archive[key] for key in ("utility", "score", "phi"))
    n = len(utility)
    assert n == 1024 and (archive["length"][utility == 0] == 360).all()
    common = paired(None, 96, *sampling_keys(generator(seed, DRAW_KEY, 0), n))
    rest = np.setdiff1d(np.arange(n), common)
    keys = sampling_keys(generator(seed, DRAW_KEY, 1), len(rest))
    scale = np.maximum(features.std(0), 1)
    counts = {}
    for arm, score in zip(ARMS, [scores[rest, 0], scores[rest, 1], None]):
        completion = rest[paired(score, 32, *keys)]
        pairs = np.vstack([common, completion])
        assert pairs.shape == (128, 2) and np.unique(pairs).size == 256
        left, right = pairs.T
        y = (1 + np.sign(utility[left] - utility[right])) / 2
        reward = fit((features[left] - features[right]) / scale, y) / scale
        folder = output / f"seed_{seed}" / arm
        folder.mkdir(parents=True, exist_ok=True)
        npz(folder / "training.npz", ids=pairs, y=y, w=reward)
        counts[arm] = dict(common_non_ties=int(sum(y[:96] != .5)),
                           completion_non_ties=int(sum(y[96:] != .5)))
    return counts


def train(job):
    seed, arm, offset, output, cache, bank = job
    torch.set_num_threads(1)
    train_seed = seed + offset
    folder = output / f"seed_{seed}" / arm
    evaluation = folder / f"eval_{train_seed}.npz"
    if not evaluation.exists():
        weights = readnp(folder / "training.npz")["w"]
        @lru_cache(maxsize=40000)
        def learned(state, successor):
            return float(feature_sum([state, successor]) @ weights)
        path = cache / f"seed_{seed}" / arm / str(train_seed)
        path.mkdir(parents=True, exist_ok=True)
        actor = blocks(train_seed, bank[0], path, False, range(4), reward=learned)
        layouts = bank[4 + SEEDS.index(seed)]
        returns = np.asarray(probe(actor, seed + 41000, layouts, 1))
        npz(evaluation, native=returns, layouts=np.asarray(layouts))
    returns = readnp(evaluation)["native"]
    assert returns.shape == (100,) and np.isfinite(returns).all()
    return dict(seed=seed, arm=arm, train_seed=train_seed, repeat=OFFSETS.index(offset)+1,
                native_return=float(returns.mean()), success=float(np.mean(returns>0)))


def run(src, manifest, output, cache, workers):
    config = json.loads(manifest.read_text())
    assert config["seeds"] == SEEDS and config["episodes"] == 1024 and not config["smoke"]
    root = Path(__file__).parent
    design = dict(source_manifest=digest(manifest), query_key=DRAW_KEY, offsets=OFFSETS,
                  dependencies={name:__import__("importlib.metadata", fromlist=["version"]).version(name)
                                for name in config["versions"]},
                  seeds=SEEDS, common=96, completion=32, ppo_steps=100000,
                  scores={str(s):digest(src/f"seed_{s}"/"scores.npz") for s in SEEDS},
                  code={p:digest(root/p) for p in ["full_episode_completion.py","query_audit_v6.py",
                        "repair_ppo.py","h6_run.py","h6_env.py","diagnose_v1.py"]})
    output.mkdir(parents=True, exist_ok=True)
    path = output/"design.json"
    if path.exists() and json.loads(path.read_text()) != design:
        raise ValueError("Existing output has a different experiment design")
    savejson(path, design)
    cache = cache / digest(path)[:16]
    counts = {str(seed):build_queries(src, output, seed) for seed in SEEDS}
    savejson(output/"label_counts.json", counts)
    jobs = [(seed, arm, offset, output, cache, config["bank"])
            for offset in OFFSETS for seed in SEEDS for arm in ARMS]
    if workers == 1:
        rows = list(map(train, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(train, jobs))
    with (output/"runs.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for seed in SEEDS:
        ret = {arm:np.array([r["native_return"] for r in rows if r["seed"]==seed and r["arm"]==arm])
               for arm in ARMS}
        summary[str(seed)] = dict(means={a:float(v.mean()) for a,v in ret.items()},
                                  paired_B_minus_A=(ret["B"]-ret["A"]).tolist())
    savejson(output/"summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("src","manifest","output","cache"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers",type=int,default=1)
    args = parser.parse_args()
    run(args.src,args.manifest,args.output,args.cache,args.workers)
