"""Audit whole-episode preference queries on the fixed DoorKey v4 pools."""
import argparse
import csv
from pathlib import Path

import numpy as np
from query_audit_v6 import paired


DIRECTIONS = np.array([(1, 0), (0, 1), (-1, 0), (0, -1)])
CLOCK_WINDOW = 12


def first_decision(states, actions):
    before = states[:-1]
    facing = (before[:, :2] + DIRECTIONS[before[:, 2]] == before[:, 3:5]).all(axis=1)
    indices = np.flatnonzero(facing & (before[:, 6] == 1) & (before[:, 9] == 1))
    if not len(indices):
        return "absent", None
    i = indices[0]
    state, after = states[i:i + 2]
    action = actions[i]
    if action == 5:
        assert after[5] == 1 and after[6] == 0
        return "unlock", state
    if action in (0, 1):
        rotation = -1 if action == 0 else 1
        assert after[2] == (state[2] + rotation) % 4 and after[6] == 1
        return "turn", state
    return "other", state


def read_events(folder, utility, lengths):
    actions, states = [], []
    for shard in sorted(folder.glob("replay_*.npz")):
        assert int(shard.stem.split("_")[1]) == len(actions), "Missing or reordered shard"
        with np.load(shard) as data:
            count = len(data["length"])
            block = slice(len(actions), len(actions) + count)
            np.testing.assert_array_equal(utility[block], data["r"])
            np.testing.assert_array_equal(lengths[block], data["length"])
            np.testing.assert_array_equal(data["flags"][:, 0], data["r"] > 0)
            assert np.all(data["flags"][data["r"] == 0, 1])
            ss, aa = data["s"], data["a"]
            si = ai = 0
            for size in data["length"]:
                event, state = first_decision(ss[si:si+size+1], aa[ai:ai+size])
                actions.append(event)
                states.append(np.full(11, -1000) if state is None else state)
                si += size + 1
                ai += size
            assert si == len(ss) and ai == len(aa)
    assert len(actions) == len(utility)
    return np.array(actions), np.array(states)


def signatures(events, states, utility):
    # Only the unlock-to-turn direction is built here. Symmetrize for random left/right order.
    match = (events[:, None] == "unlock") & (events[None, :] == "turn")
    for col in states[:, :-1].T:
        match &= col[:, None] == col[None, :]
    gap = np.abs(states[:, -1, None] - states[None, :, -1])
    goal = utility > 0
    forward = goal[:, None] & ~goal[None, :]
    reverse = ~goal[:, None] & goal[None, :]
    loose = match & (gap <= CLOCK_WINDOW)
    entries = {"primary": loose & forward, "exact_clock": match & (gap == 0) & forward,
               "reverse_outcome": loose & reverse, "either_outcome": loose}
    return {name: mask | mask.T for name, mask in entries.items()}


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def audit(folder, seed, draws):
    with np.load(folder / "scores.npz") as data:
        utility, scores, lengths = data["utility"], data["score"], data["length"]
    n = len(utility)
    events, states = read_events(folder, utility, lengths)
    masks = signatures(events, states, utility)
    opportunity = dict(seed=seed, episodes=n, successes=int(sum(utility > 0)))
    for event in ("unlock", "turn", "other", "absent"):
        for outcome, selected in [("success", utility > 0), ("timeout", utility == 0)]:
            opportunity[f"{event}_{outcome}"] = int(sum((events == event) & selected))
    rng = np.random.default_rng(np.random.SeedSequence([seed, 41000, 3]))
    random_keys = (rng.random(n), rng.exponential(size=n), rng.random(n))
    original, pairs = {}, []
    for arm, score in zip("ABCD", [scores[:, 0], scores[:, 1], scores[:, 2], None]):
        with np.load(folder / f"queries_{arm}.npz") as data:
            ids = data["ids"]
            k = len(ids)
            np.testing.assert_array_equal(paired(score, k, *random_keys), ids)
            left, right = ids.T
            np.testing.assert_array_equal((1 + np.sign(utility[left] - utility[right]))/2, data["y"])
        original[arm] = {name: int(mask[left, right].sum()) for name, mask in masks.items()}
        for l, r in ids:
            pairs.append(dict(seed=seed, arm=arm, left=l, right=r, left_event=events[l],
                              right_event=events[r], left_return=utility[l], right_return=utility[r],
                              **{name: int(mask[l, r]) for name, mask in masks.items()}))
    rng = np.random.default_rng(np.random.SeedSequence([seed, 62026, 6]))
    counts = np.zeros((draws, 2, len(masks)), dtype=int)
    for draw in range(draws):
        keys = (rng.random(n), rng.exponential(size=n), rng.random(n))
        for arm in range(2):
            left, right = paired(scores[:, arm], k, *keys).T
            counts[draw, arm] = [mask[left, right].sum() for mask in masks.values()]
    rows = []
    for i, (metric, mask) in enumerate(masks.items()):
        a, b = counts[:, :, i].T
        delta = b - a
        available = int(mask.sum() // 2)
        rows.append(dict(seed=seed, metric=metric, labels=k, draws=draws, available_pairs=available,
                         uniform_expected=k * available / (n*(n-1)/2),
                         **{f"original_{arm}": original[arm][metric] for arm in original},
                         mean_A=a.mean(), mean_B=b.mean(), mean_B_minus_A=delta.mean(),
                         fraction_B_below_A=(delta < 0).mean(), fraction_B_above_A=(delta > 0).mean(),
                         mc_se=delta.std(ddof=1)/np.sqrt(draws)))
    return rows, opportunity, pairs


def run(src, out, seeds, draws=2000):
    if draws < 2 or src.resolve() == out.resolve() or src.resolve() in out.resolve().parents:
        raise ValueError("Use separate output and at least two draws")
    results, opportunities, originals = [], [], []
    for seed in seeds:
        rows, opportunity, pairs = audit(src / f"seed_{seed}", seed, draws)
        results.extend(rows)
        opportunities.append(opportunity)
        originals.extend(pairs)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "decision_coverage.csv", results)
    write_csv(out / "first_opportunities.csv", opportunities)
    write_csv(out / "original_queries.csv", originals)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[103, 211, 307])
    parser.add_argument("--draws", type=int, default=2000)
    args = parser.parse_args()
    for row in run(args.source, args.output, args.seeds, args.draws):
        if row["metric"] == "primary":
            print(row)
