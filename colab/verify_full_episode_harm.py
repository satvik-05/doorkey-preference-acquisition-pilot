"""Check full-episode harm bounds against saved DoorKey data and native dynamics."""
import copy
import json
from collections import deque
from fractions import Fraction as F
from math import comb, floor
from pathlib import Path

import numpy as np

from h6_env import GOAL, H, new_env, reset, state
from query_audit_v6 import paired


ROOT = Path(__file__).resolve().parents[1] / "results" / "doorkey_bottleneck_planning"
N = 1024
M = 256
UNIT = 10**6


def down(value, digits=6):
    return floor(value * 10**digits) / 10**digits


def up(value, digits=6):
    return -down(-value, digits)


def archive_bound(pool):
    folder = ROOT / f"pool_{pool}"
    means, returns = [], []
    for path in sorted(folder.glob("shard_*.npz")):
        with np.load(path) as data:
            logs, lengths = data["logp"], data["length"]
            returns.extend(data["utility"])
        start = 0
        for length in lengths:
            end = start + length
            means.append(logs[start:end, :2].mean(axis=0))
            start = end
        assert start == len(logs)
    scores = np.array(means)
    returns = np.array(returns)
    assert scores.shape == (N, 2) and np.isfinite(scores).all()
    rng = np.random.default_rng(np.random.SeedSequence([1147931, 2, pool]))
    keys = rng.random(N), rng.exponential(size=N), rng.random(N)
    for i, arm in enumerate(("A", "B")):
        with np.load(folder / f"{arm}.npz") as saved:
            ids = paired(scores[:, i], M // 2, *keys)
            np.testing.assert_array_equal(ids, saved["ids"])
            left, right = returns[ids].T
            np.testing.assert_array_equal((1 + np.sign(left - right)) / 2, saved["labels"])

    a, b = np.round(scores, 12).T
    goals = np.flatnonzero(returns > 0)
    j = len(goals)
    assert j < M
    if not j:
        return j, F(0), F(0)
    worst_a = [int(np.count_nonzero(a >= a[i])) for i in goals]
    best_b = [1 + int(np.count_nonzero(b > b[i])) for i in goals]
    # Outward rounding in units of one millionth, followed by exact arithmetic.
    a_low = sum(UNIT // r for r in worst_a)
    b_high = sum((UNIT + r - 1) // r for r in best_b)
    total_high = sum((UNIT + r - 1) // r for r in range(1, N + 1))
    remaining_low = sum(UNIT // r for r in range(1, N + 1))
    avoid_b = F(1)
    for rank in range(1, M + 1):
        avoid_b *= max(F(0), 1 - F(b_high, remaining_low))
        remaining_low -= UNIT // rank
    reveal_a = F(M - j, M - 1) * (1 - (1 - F(a_low, total_high)) ** M)
    return j, reveal_a, 1 - avoid_b


def native_graph(layouts):
    """Enumerate the union of reachable physical states, retaining each layout's start."""
    ids, starts = {}, []
    queue = deque()
    for layout in layouts:
        env = new_env()
        objects = reset(env, layout)
        core = state(env, *objects)[:-1]
        if core in ids:
            env.close()
        else:
            ids[core] = len(ids)
            queue.append((env, objects))
        starts.append(ids[core])
    rows = []
    while queue:
        env, objects = queue.popleft()
        assert ids[state(env, *objects)[:-1]] == len(rows)
        row = []
        for action in range(7):
            clone, copied = copy.deepcopy((env, objects))
            clone.step_count = 0  # Physical dynamics are stationary. DP applies the clock.
            _, reward, end, cut, _ = clone.step(action)
            core = state(clone, *copied)[:-1]
            assert not cut and end == (core[:2] == GOAL)
            assert reward == (1 - .9 / H if end else 0)
            if end:
                row.append(-1)
                clone.close()
            elif core in ids:
                row.append(ids[core])
                clone.close()
            else:
                ids[core] = len(ids)
                row.append(ids[core])
                queue.append((clone, copied))
        rows.append(row)
        env.close()
    return np.array(rows), starts


def uniform_values(edges, starts):
    # Integer numerator for the sum over all remaining uniform command strings.
    # The last entry holds the payoff of a transition reaching the goal this step.
    values = np.zeros(len(edges) + 1, dtype=object)
    suffixes = 1
    for t in range(H, 0, -1):
        values[-1] = (10 * H - 9 * t) * suffixes
        values[:-1] = values[edges].sum(axis=1)
        suffixes *= 7
    return [F(values[s], 10 * H * suffixes) for s in starts]


def witness(path, edges, start, default):
    layout = 10295
    current = start
    for t, action in enumerate(path, 1):
        if action in (3, 5):
            assert edges[current, 2] == edges[current, 6] == current
        current = edges[current, action]
        assert (current == -1) == (t == len(path))
    assert len(path) == 18 and [path.index(3) + 1, path.index(5) + 1] == [6, 12]
    reachable = {start}
    for t in range(1, len(path) + 1):
        reachable = set(edges[list(reachable)].ravel())
        assert (-1 in reachable) == (t == len(path))

    # At either scheduled gate the progress probability is 1/32.
    # Rational comparisons verify both log-score inequalities without float logs.
    p, q = F(1, 32), F(1, N)
    success_product = (p * p) ** (H // len(path))
    assert F(1, 2) ** (H - len(path)) < success_product
    assert p * (1 - p) * F(999, 1000) ** H / 999**19 > success_product
    tail = N * comb(H, 20) * F(1, 1000) ** 20
    assert tail < F(1, 10**22)
    assert sum(F(1, r) for r in range(1, N + 1)) < 8
    assert sum(F(1, r) for r in range(M, N + 1)) > F(4, 3)

    rank_one = 1 - F(7, 8) ** M
    reveal_a = (1 - (1 - q) ** N) * rank_one - F(1, M - 1)
    reveal_b = F(1, 65) + F(3 * M, 4 * (N - 64 + 1)) + tail
    optimal = 1 - F(9 * len(path), 10 * H)
    loss = (reveal_a - reveal_b) * (optimal - default)
    return dict(layout=layout, shortest=len(path), native_optimal=float(optimal),
                native_uniform_upper=up(default, 9), A_reveal_lower=down(reveal_a),
                B_reveal_upper=up(reveal_b), reveal_gap_lower=down(reveal_a - reveal_b),
                native_loss_lower=down(loss))


if __name__ == "__main__":
    bounds = []
    print("pool goals  A_reveal_lower  B_reveal_upper  difference_lower", flush=True)
    for pool in json.loads((ROOT / "design.json").read_text())["pools"]:
        goals, a, b = archive_bound(pool)
        bounds.append(a - b)
        print(pool, goals, down(a), up(b), down(a - b), flush=True)
    mean_gap = sum(bounds) / len(bounds)
    print("equal_pool_mean_difference_lower", down(mean_gap), flush=True)
    bank = json.loads((ROOT / "plans.json").read_text())
    layouts, paths = bank["layouts"], bank["shortest_paths"]
    edges, starts = native_graph(layouts)
    defaults = uniform_values(edges, starts)
    # Exact shortest distances for every reachable state that can reach a goal.
    distance = np.full(len(edges) + 1, H + 1)
    distance[-1] = 0
    for _ in range(H):
        updated = np.minimum(distance[:-1], 1 + distance[edges].min(axis=1))
        if np.array_equal(distance[:-1], updated):
            break
        distance[:-1] = updated
    np.testing.assert_array_equal(distance[starts], [len(path) for path in paths])
    optimal = sum(1 - F(9 * len(path), 10 * H) for path in paths) / len(paths)
    default = sum(defaults) / len(defaults)
    print("heldout", dict(layouts=len(layouts), states=len(edges), native_optimal=float(optimal),
                          native_uniform_upper=up(default, 9),
                          native_loss_lower=down(mean_gap * (optimal - default))), flush=True)
    i = layouts.index(10295)
    print("unconditional_witness", json.dumps(witness(paths[i], edges, starts[i], defaults[i]), indent=2))
