"""Policy-generated one-step rollouts with a controlled within-action shift."""
import csv
import json
from pathlib import Path

import numpy as np

from query_audit_v6 import paired


RARE_RATE = 1 / 256
EPISODES = 1024
LABELS = 128
EVAL_EPISODES = 16384
POOLS = 512
MASTER_SEED = 20261124


def reset(rng, n):
    """Reset n independent one-step games. The observation is common or rare."""
    return rng.random(n) < RARE_RATE


def act(rare, physical_key, button_key, try_button_share):
    trying = physical_key < .5
    share = np.where(rare & trying, try_button_share, .5)
    return 2 * (~trying).astype(int) + (button_key >= share)


def step(rare, command, world):
    """All states terminate. Only trying in a rare state can earn a reward."""
    return world * (rare & (command < 2)).astype(int)


def log_score(rare, command, share):
    conditional = np.where(rare & (command < 2), share, .5)
    return np.log(.5 * np.where(command % 2 == 0, conditional, 1 - conditional))


def prefer_and_learn(rare_try, native, pairs):
    """A tie leaves the learner indifferent. It chooses stay by default."""
    left, right = pairs.T
    labels = np.sign(native[left] - native[right])
    direction = rare_try[left].astype(int) - rare_try[right].astype(int)
    return bool(np.any(direction * labels > 0)), int(np.count_nonzero(labels))


def evaluate(rare_try, outcomes, pairs, test_states):
    at_decision, overall, counts = [], [], []
    for world, native in zip((-1, 1), outcomes):
        choose_try, count = prefer_and_learn(rare_try, native, pairs)
        command = 0 if choose_try else 2
        at_decision.append(step(np.array([True]), command, world)[0])
        overall.append(step(test_states, command, world).mean())
        counts.append(count)
    assert counts[0] == counts[1]
    return dict(labels=counts[0], informed=int(counts[0] > 0),
                rare_return=float(np.mean(at_decision)), return_all=float(np.mean(overall)))


def replace_one(rare_try, a, b, rng):
    """Retain 127 B comparisons. Target and sham both replace the same slot."""
    left, right = a.T
    witnesses = a[rare_try[left] != rare_try[right]]
    witness = witnesses[0]
    informative_id = witness[rare_try[witness]][0]
    occupied = np.flatnonzero((b == informative_id).any(axis=1))
    slot = int(occupied[0]) if occupied.size else int(rng.integers(len(b)))
    fresh_zero = np.flatnonzero(~rare_try & ~np.isin(np.arange(len(rare_try)), b))
    zeros = rng.choice(fresh_zero, 3, replace=False)
    target, sham = b.copy(), b.copy()
    target[slot] = [informative_id, zeros[0]]
    sham[slot] = zeros[1:]
    assert np.unique(target).size == np.unique(sham).size == 2 * LABELS
    return target, sham


def run_pool(index):
    streams = np.random.SeedSequence([MASTER_SEED, index]).spawn(4)
    collect, query, test, intervention = map(np.random.default_rng, streams)
    rare = reset(collect, EPISODES)
    action_key, button_key = collect.random((2, EPISODES))
    cmd = act(rare, action_key, button_key, .9)
    probe = act(rare, action_key, button_key, .1)
    rare_try = rare & (cmd < 2)
    outcomes = [step(rare, cmd, world) for world in (-1, 1)]
    assert np.array_equal(cmd < 2, probe < 2)
    for world, native in zip((-1, 1), outcomes):
        np.testing.assert_array_equal(native, step(rare, probe, world))
    test_states = reset(test, EVAL_EPISODES)
    keys = (query.random(EPISODES), query.exponential(size=EPISODES), query.random(EPISODES))
    a = paired(log_score(rare, cmd, .9), LABELS, *keys)
    b = paired(log_score(rare, cmd, .1), LABELS, *keys)
    # In the common state all four commands are physically equivalent.
    physical = paired(np.log(np.where(rare, .5, 1.)), LABELS, *keys)
    uniform = paired(None, LABELS, *keys)
    row = dict(pool=index, rare_states=int(rare.sum()), rare_tries=int(rare_try.sum()),
               button1_A=int((rare_try & (cmd == 0)).sum()),
               button1_B_probe=int((rare_try & (probe == 0)).sum()),
               physical_changes=int(np.sum((cmd < 2) != (probe < 2))),
               test_rare=int(test_states.sum()))
    for arm, pairs in zip(("A","B","effect","uniform"), (a,b,physical,uniform)):
        metrics = evaluate(rare_try, outcomes, pairs, test_states)
        row.update({f"{arm}_{k}": v for k, v in metrics.items()})
    eligible = row["A_informed"] and not row["B_informed"]
    for arm in ("restore", "sham"):
        for metric in ("labels","informed","rare_return","return_all"):
            row[f"{arm}_{metric}"] = None
    if eligible:
        for arm, pairs in zip(("restore","sham"), replace_one(rare_try, a, b, intervention)):
            metrics = evaluate(rare_try, outcomes, pairs, test_states)
            row.update({f"{arm}_{k}": v for k, v in metrics.items()})
    return row


def run(output, pools=POOLS):
    if pools < 2:
        raise ValueError("At least two independent pools are required")
    rows = [run_pool(i) for i in range(pools)]
    def column(key):
        return np.array([r[key] for r in rows])
    results = dict(pools=pools, master_seed=MASTER_SEED, episodes_per_pool=EPISODES,
                   labels_per_arm=LABELS, test_episodes_per_world_pool=EVAL_EPISODES,
                   rare_rate=RARE_RATE, numpy_version=np.__version__,
                   no_rare_try=int(sum(column("rare_tries")==0)), rare_tries=int(sum(column("rare_tries"))),
                   rare_states=int(sum(column("rare_states"))),
                   button1_A=int(sum(column("button1_A"))), button1_B_probe=int(sum(column("button1_B_probe"))),
                   physical_changes=int(sum(column("physical_changes"))))
    results["arms"] = {arm:{key:float(column(f"{arm}_{key}").mean()) for key in
                            ("labels","informed","rare_return","return_all")} for arm in ("A","B","effect","uniform")}
    results["A_minus_B"] = {}
    for metric in ("labels","informed","rare_return","return_all"):
        d = column(f"A_{metric}") - column(f"B_{metric}")
        diff, se = float(d.mean()), float(d.std(ddof=1)/np.sqrt(pools))
        results["A_minus_B"][metric] = dict(mean=diff, paired_se=se,
                                            approx_95_interval=[diff-1.96*se,diff+1.96*se])
    eligible = [r for r in rows if r["restore_informed"] is not None]
    results["rescue_eligible"] = len(eligible)
    results["B_only_informed"] = int(sum((column("A_informed")==0) & (column("B_informed")==1)))
    results["conditional_rescue"] = {arm:{key:float(np.mean([r[f"{arm}_{key}"] for r in eligible]))
        if eligible else None for key in ("informed","rare_return","return_all")} for arm in ("B","restore","sham")}
    output.mkdir(exist_ok=True, parents=True)
    with (output/"per_pool.csv").open("w",newline="",encoding="utf-8") as f:
        w = csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    (output/"results.json").write_text(json.dumps(results,indent=2)+"\n",encoding="utf-8")
    return results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.output), indent=2))
