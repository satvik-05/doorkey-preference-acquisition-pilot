"""Repeat the two-feature native planner comparison on existing DoorKey replay."""
import csv
import json
from pathlib import Path

import numpy as np

from bottleneck_learning import paired_summary, write_rows
from bottleneck_planning import CHUNK, EPISODES, H, LABELS, MASTER, choice, evaluate
from full_episode_completion import sampling_keys
from h6_run import fit, generator, npz
from query_audit_v6 import paired

RESULTS = Path(__file__).resolve().parents[1] / "results"
OUT = RESULTS / "uniform_replication"
POOLS = range(800, 824)
ARMS = ("A", "uniform", "B")


def source_episodes(folder, compact, pool):
    """Use the full archive when present. The tagged compact copy has the same inputs."""
    if not list(folder.glob("shard_*.npz")):
        return compact[str(pool)]
    episodes = []
    for start in range(0, EPISODES, CHUNK):
        with np.load(folder / f"shard_{start:04}.npz") as shard:
            lengths, rewards, logs = (shard[key] for key in ("length", "utility", "logp"))
            assert len(lengths) == CHUNK and lengths.sum() == len(logs)
            offset = 0
            for length, reward in zip(lengths, rewards):
                scores = logs[offset:offset + length, :2].mean(axis=0)
                episodes.append([length, reward, *scores])
                offset += length
    episodes = np.asarray(episodes)
    if str(pool) in compact:
        np.testing.assert_array_equal(episodes, compact[str(pool)])
    return episodes


def evaluate_pool(pool, episodes, layouts, plans):
    assert episodes.shape == (EPISODES, 4)
    lengths, rewards, score_a, score_b = episodes.T
    success = rewards > 0
    np.testing.assert_allclose(rewards, success * (1 - 0.9 * lengths / H))
    features = np.column_stack([success, success * (1 - lengths / H)])
    keys = sampling_keys(generator(MASTER, 2, pool), EPISODES)
    rows, arrays, evaluated = [], {}, {}
    for arm, scores in zip(ARMS, (score_a, None, score_b)):
        ids = paired(scores, LABELS, *keys)
        assert ids.shape == (LABELS, 2) and np.unique(ids).size == 2 * LABELS
        left, right = ids.T
        signs = np.sign(rewards[left] - rewards[right])
        weights = fit(features[left] - features[right], (1 + signs) / 2)
        modes = [choice(weights, len(plan)) for plan in plans]
        returns = []
        for index, (layout, plan, mode) in enumerate(zip(layouts, plans, modes)):
            if (index, mode) not in evaluated:
                evaluated[index, mode] = evaluate(pool, index, layout, plan, mode)
            returns.append(evaluated[index, mode])
        if arm in ("A", "B"):
            with np.load(RESULTS / f"milestone_teacher/pool_{pool}/{arm}_native.npz") as archive:
                np.testing.assert_array_equal(ids, archive["ids"])
                np.testing.assert_array_equal(signs, archive["signs"])
                np.testing.assert_allclose(returns, archive["returns"], atol=1e-12, rtol=0)
        rows.append(dict(pool=pool, arm=arm, successes=int(success.sum()),
                         success_timeout=int((success[left] != success[right]).sum()),
                         strict=int(np.count_nonzero(signs)), native_return=np.mean(returns)))
        for name, value in dict(ids=ids, signs=signs, weights=weights, returns=returns).items():
            arrays[f"{pool}_{arm}_{name}"] = value
    return rows, arrays


def contrasts(rows, pools, study):
    values = {(int(row["pool"]), row["arm"]): float(row["native_return"]) for row in rows}
    summaries = []
    for first, second in (("A", "uniform"), ("uniform", "B"), ("A", "B")):
        delta = np.array([values[pool, first] - values[pool, second] for pool in pools])
        delta[np.abs(delta) <= 1e-12] = 0
        stats = paired_summary(delta)
        lo, hi = stats["interval95"]
        summaries.append(dict(study=study, first=first, second=second, mean=stats["mean"],
                              lower95=lo, upper95=hi, wins=stats["positive"], losses=stats["negative"],
                              ties=stats["ties"], exact_sign_p=stats["sign_p"]))
    return summaries


def run():
    OUT.mkdir(exist_ok=True)
    compact_path = OUT / "episode_inputs.npz"
    compact = {}
    if compact_path.exists():
        with np.load(compact_path) as archive:
            compact = dict(archive)
    bank = json.loads((RESULTS / "doorkey_bottleneck_planning/plans.json").read_text())
    layouts, plans = bank["layouts"], bank["shortest_paths"]
    assert len(layouts) == len(plans) == 100
    rows, inputs, audit = [], {}, {}
    for pool in POOLS:
        inputs[str(pool)] = source_episodes(RESULTS / f"milestone_teacher/pool_{pool}", compact, pool)
        group, arrays = evaluate_pool(pool, inputs[str(pool)], layouts, plans)
        rows.extend(group)
        audit.update(arrays)
        print(f"Verified pool {pool}", flush=True)
    if not compact_path.exists():
        npz(compact_path, **inputs)
    npz(OUT / "queries_and_fits.npz", **audit)
    write_rows(OUT / "per_arm.csv", rows)
    totals = []
    for arm in ARMS:
        group = [row for row in rows if row["arm"] == arm]
        totals.append(dict(arm=arm, pools=len(group), strict=sum(row["strict"] for row in group),
                           success_timeout=sum(row["success_timeout"] for row in group),
                           pools_with_strict=sum(row["strict"] > 0 for row in group),
                           mean_return=np.mean([row["native_return"] for row in group])))
    write_rows(OUT / "arm_totals.csv", totals)
    with (RESULTS / "doorkey_bottleneck_planning/per_arm.csv").open() as stream:
        previous = list(csv.DictReader(stream))
    summary = contrasts(previous, range(700, 712), "original") + contrasts(rows, POOLS, "later")
    write_rows(OUT / "contrasts.csv", summary)


if __name__ == "__main__":
    run()
