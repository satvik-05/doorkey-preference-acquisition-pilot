"""Full-episode preference acquisition, matched PPO, and fixed-budget restoration."""
import argparse
import csv
import hashlib
import importlib.metadata as metadata
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from scipy.stats import binomtest, t

from bottleneck_rollouts import EPISODES, MASTER, POOLS
from diagnose_v1 import probe
from full_episode_completion import digest, sampling_keys
from h6_env import feature_sum
from h6_run import fit, generator, npz, readnp, savejson
from query_audit_v6 import paired
from repair_ppo import blocks


LABELS = 128
REPEATS = 2
ARMS = ("A", "B", "effect", "uniform")


def write_rows(path, rows):
    temp = path.with_suffix(".part")
    with temp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def restore_one(original_a, original_b, returns, rng):
    """Choose the first A witness that can replace one B pair without ID reuse."""
    if np.any(returns[original_b[:, 0]] != returns[original_b[:, 1]]):
        return {}, "B already has a non-tie"
    goal = returns > 0
    witnesses = original_a[goal[original_a[:, 0]] != goal[original_a[:, 1]]]
    if not len(witnesses):
        return {}, "no success-versus-timeout pair in A"
    for witness in witnesses:
        collisions = np.flatnonzero(np.isin(original_b, witness).any(axis=1))
        if len(collisions) > 1:
            continue
        slot = int(collisions[0]) if len(collisions) else int(rng.integers(LABELS))
        unused = ~np.isin(np.arange(len(goal)), np.r_[original_b.ravel(), witness])
        sham_pair = rng.choice(np.flatnonzero(unused & ~goal), 2, replace=False)
        restored, sham = original_b.copy(), original_b.copy()
        restored[slot], sham[slot] = witness, sham_pair
        return {"restored": restored, "sham": sham}, f"replaced slot {slot}"
    return {}, "no unique-ID one-pair replacement available"


def weight_id(weights):
    return hashlib.sha256(np.asarray(weights, dtype="<f8").tobytes()).hexdigest()


def prepare(pool_id, folder):
    data = readnp(folder / "pool.npz")
    features, returns, scores = (data[key] for key in ("phi", "utility", "score"))
    assert features.shape == (EPISODES, 12) and scores.shape == (EPISODES, 3)
    assert np.isfinite(scores).all()
    scale = np.maximum(features.std(axis=0), 1.)
    rng = generator(MASTER, 2, pool_id)
    keys = sampling_keys(rng, EPISODES)
    pairs = {arm: paired(score, LABELS, *keys) for arm, score in
             zip(ARMS, (scores[:, 0], scores[:, 1], scores[:, 2], None))}
    extra, status = restore_one(pairs["A"], pairs["B"], returns, generator(MASTER, 3, pool_id))
    pairs.update(extra)
    diagnostics, groups = [], {}
    for arm, ids in pairs.items():
        assert ids.shape == (LABELS, 2) and np.unique(ids).size == 2*LABELS
        left, right = ids.T
        y = (1+np.sign(returns[left]-returns[right]))/2
        weights = fit((features[left]-features[right])/scale, y)/scale
        key = weight_id(weights)
        groups.setdefault(key, []).append(arm)
        npz(folder/f"queries_{arm}.npz", ids=ids, y=y, weights=weights)
        diagnostics.append(dict(pool=pool_id, arm=arm, non_ties=int(np.sum(y != .5)),
               success_timeout=int(np.sum((returns[left]>0) != (returns[right]>0))),
               selected_successes=int(np.sum(returns[ids]>0)), rescue_status=status,
               weight_digest=key))
    if extra:
        assert weight_id(readnp(folder/"queries_sham.npz")["weights"]) == weight_id(
            readnp(folder/"queries_B.npz")["weights"])
        for ids in extra.values():
            assert np.count_nonzero(np.any(ids != pairs["B"], axis=1)) == 1
    return groups, diagnostics


def learn(job):
    pool_id, repeat, key, arms, out, cache, training_bank, evaluation_bank = job
    torch.set_num_threads(1)
    folder = out / f"pool_{pool_id:02}"
    weights = readnp(folder/f"queries_{arms[0]}.npz")["weights"]
    assert weight_id(weights) == key
    training_seed = int(generator(MASTER, 4, pool_id, repeat).integers(2**30))
    eval_seed = int(generator(MASTER, 5, pool_id, repeat).integers(2**30))
    result = folder/f"eval_{repeat}_{key}.npz"
    if not result.exists():
        @lru_cache(maxsize=40000)
        def learned_reward(s, next_s):
            return float(feature_sum([s, next_s]) @ weights)
        checkpoints = cache/f"pool_{pool_id:02}"/f"{repeat}_{key}"
        checkpoints.mkdir(exist_ok=True, parents=True)
        policy = blocks(training_seed, training_bank, checkpoints, False, range(4), reward=learned_reward)
        native = probe(policy, eval_seed, evaluation_bank, 1)
        npz(result, native=native, layouts=evaluation_bank, training_seed=training_seed, eval_seed=eval_seed)
    saved = readnp(result)
    np.testing.assert_array_equal(saved["layouts"], evaluation_bank)
    assert saved["training_seed"] == training_seed and saved["eval_seed"] == eval_seed
    native = saved["native"]
    assert native.shape == (100,) and np.all((native>=0)&(native<=1))
    print("Evaluated", pool_id, repeat, "/".join(arms), flush=True)
    return [dict(pool=pool_id, repeat=repeat, arm=arm, training_seed=training_seed,
                 eval_seed=eval_seed, native_return=float(native.mean()), success=float(np.mean(native>0)),
                 weight_digest=key) for arm in arms]


def paired_summary(differences):
    values = np.asarray(differences, dtype=float)
    if not len(values):
        return dict(pools=0, mean=None, interval95=None, positive=0, negative=0, ties=0, sign_p=None)
    mean = float(values.mean())
    radius = float(t.ppf(.975,len(values)-1)*values.std(ddof=1)/np.sqrt(len(values))) if len(values)>1 else None
    positive, negative = int(sum(values>0)), int(sum(values<0))
    return dict(pools=len(values), mean=mean, interval95=[mean-radius,mean+radius] if radius is not None else None,
                positive=positive, negative=negative, ties=len(values)-positive-negative,
                sign_p=float(binomtest(positive,positive+negative).pvalue) if positive+negative else None)


def summarize(runs, queries):
    primary, uniform, effect, rescue, label_diff = [], [], [], [], []
    pools = []
    for i in range(POOLS):
        rows = [r for r in runs if r["pool"] == i]
        vals, success = {}, {}
        for arm in sorted({r["arm"] for r in rows}):
            subset = [r for r in rows if r["arm"] == arm]
            assert sorted(r["repeat"] for r in subset) == list(range(REPEATS))
            vals[arm] = float(np.mean([r["native_return"] for r in subset]))
            success[arm] = float(np.mean([r["success"] for r in subset]))
        dif = vals["A"]-vals["B"]
        primary.append(dif)
        uniform.append(vals["uniform"]-vals["B"])
        effect.append(vals["effect"]-vals["B"])
        if "restored" in vals:
            rescue.append(vals["restored"]-vals["sham"])
        counts = {r["arm"]:r["success_timeout"] for r in queries if r["pool"]==i}
        label_diff.append(counts["A"]-counts["B"])
        result = dict(pool=i, A_minus_B=dif, labels_A=counts["A"],labels_B=counts["B"])
        for arm in (*ARMS, "restored", "sham"):
            result[f"{arm}_return"] = vals.get(arm)
            result[f"{arm}_success"] = success.get(arm)
        pools.append(result)
    stats=paired_summary(primary)
    supported = stats["mean"]>=.02 and stats["interval95"][0]>0 and np.mean(label_diff)>0
    return pools, dict(primary_A_minus_B=stats, uniform_minus_B=paired_summary(uniform),
             effect_minus_B=paired_summary(effect), restored_minus_sham_conditional=paired_summary(rescue),
             mean_A_minus_B_success_timeout_labels=float(np.mean(label_diff)),
             prespecified_support=bool(supported))


def run(manifest, out, cache, workers, subset=None):
    cfg = json.loads(manifest.read_text())
    root = Path(__file__).parent
    collection = json.loads((out/"collection_design.json").read_text())
    assert collection["manifest"] == digest(manifest) and collection["pools"] == POOLS
    assert collection["protocol"] == digest(root.parent/"DOORKEY_BOTTLENECK_PROTOCOL.md")
    if subset is None:
        assert len(json.loads((out/"collection.json").read_text())) == POOLS
        selected_pools=list(range(POOLS))
    else:
        selected_pools=sorted(set(subset))
        if not selected_pools or any(i<0 or i>=POOLS for i in selected_pools):
            raise ValueError("Invalid pool IDs")
    sources = ("bottleneck_learning.py","h6_run.py","h6_env.py","query_audit_v6.py",
               "repair_ppo.py","diagnose_v1.py","full_episode_completion.py")
    design = dict(collection=digest(out/"collection_design.json"), labels=LABELS, repeats=REPEATS,
        sources={name:digest(root/name) for name in sources},
        versions={name:metadata.version(name) for name in cfg["versions"]})
    mark = out/"learning_design.json"
    if mark.exists() and json.loads(mark.read_text())!=design:
        raise ValueError("Existing experiment design differs")
    if not mark.exists():
        savejson(mark,design)
    cache = cache/digest(mark)[:16]
    train_bank, eval_bank = cfg["bank"][0], cfg["bank"][4]
    assert len(eval_bank)==100 and set(eval_bank).isdisjoint(train_bank) and set(eval_bank).isdisjoint(cfg["bank"][1])
    jobs, diagnostics = [], []
    for i in selected_pools:
        pool_folder=out/f"pool_{i:02}"
        assert json.loads((pool_folder/"collection.json").read_text())["episodes"]==EPISODES
        input_mark=pool_folder/"learning_input.json"
        input_hash=dict(pool=digest(pool_folder/"pool.npz"),learning_design=digest(mark))
        if input_mark.exists() and json.loads(input_mark.read_text())!=input_hash:
            raise ValueError("Training inputs changed within an existing pool")
        if not input_mark.exists():
            savejson(input_mark,input_hash)
        groups, rows = prepare(i, pool_folder)
        diagnostics.extend(rows)
        for repeat in range(REPEATS):
            for key, arms in groups.items():
                jobs.append((i,repeat,key,arms,out,cache,train_bank,eval_bank))
    if subset is None:
        write_rows(out/"query_diagnostics.csv", diagnostics)
    print("Distinct training jobs",len(jobs),flush=True)
    with ProcessPoolExecutor(max_workers=workers) as executor:
        runs = [r for batch in executor.map(learn,jobs) for r in batch]
    if subset is not None:
        return
    write_rows(out/"runs.csv",runs)
    pools, report = summarize(runs,diagnostics)
    write_rows(out/"pool_results.csv",pools)
    report["distinct_training_jobs"]=len(jobs)
    savejson(out/"summary.json",report)
    print(json.dumps(report,indent=2),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("manifest","out","cache"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--pools",type=int,nargs="+",help="Run only these completed pools; omit to verify and summarize the entire study")
    args=parser.parse_args()
    run(args.manifest,args.out,args.cache,args.workers,args.pools)
