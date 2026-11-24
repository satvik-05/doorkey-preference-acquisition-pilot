"""Two known-world preference tasks with exhaustive and Monte Carlo evaluation."""
import argparse
import json
from fractions import Fraction
from itertools import permutations
from pathlib import Path

import numpy as np

from query_audit_v6 import paired


POLICIES = np.array([[.45, .05, .25, .25], [.05, .45, .25, .25]])
DEFAULT_DRAWS = 20_000
DEFAULT_SEED = 20261123


def evaluate(ids, commands):
    """Evaluate the learned physical action in both possible hidden worlds."""
    tries = (commands < 2).astype(int)
    left, right = ids.T
    has_evidence = bool(np.any(tries[left] != tries[right]))
    world_returns = []
    for world in (-1, 1):
        # The learner sees which episodes were compared and the teacher's preference.
        labels = np.sign(world * (tries[left] - tries[right]))
        try_preferred = np.any(labels * (tries[left] - tries[right]) > 0)
        # Stay on posterior indifference. Either action has the same prior value.
        world_returns.append(world if try_preferred else 0)
    return has_evidence, sum(world_returns) / 2


def exact_task():
    rows = []
    for logged_button in (0, 1):
        commands = np.array([logged_button, 2, 3])
        for arm, policy in zip("AB", POLICIES):
            order = np.argsort(-policy[commands], kind="stable")
            weights = dict(zip(order, [Fraction(1, i) for i in (1, 2, 3)]))
            total = sum(weights.values())
            mass = inclusion = value = Fraction(0)
            for left, right in permutations(range(3), 2):
                probability = weights[left]/total * weights[right]/(total - weights[left])
                learned, reward = evaluate(np.array([[left, right]]), commands)
                mass += probability
                inclusion += probability * learned
                value += probability * Fraction(reward)
            assert mass == 1
            rows.append(dict(try_button=logged_button + 1, arm=arm,
                             inclusion=str(inclusion), expected_return=str(value)))
    values = [Fraction(row["expected_return"]) for row in rows]
    assert values[0] - values[1] == values[3] - values[2] == Fraction(133, 660)
    return rows


def run(output, draws=DEFAULT_DRAWS, seed=DEFAULT_SEED):
    if draws < 2:
        raise ValueError("At least two draws required for a Monte Carlo standard error")
    exact = exact_task()
    n, k = 1024, 128
    commands = np.full(n, 2, dtype=int)
    commands[1::2] = 3
    commands[0] = 0
    reverse = commands.copy()
    reverse[0] = 1
    raw = np.log(POLICIES[:, commands])
    np.testing.assert_array_equal(np.log(POLICIES[:, reverse]), raw[::-1])
    effect_masses = POLICIES.reshape(2, 2, 2).sum(axis=2)
    np.testing.assert_array_equal(effect_masses, np.full((2, 2), .5))
    np.testing.assert_array_equal(np.sort(POLICIES[0]), np.sort(POLICIES[1]))
    effect = np.log(effect_masses[0, (commands >= 2).astype(int)])
    rng = np.random.default_rng(seed)
    conditions = ["raw_A", "raw_B", "physical_effect", "uniform"]
    indicators = np.zeros((draws, len(conditions)), dtype=bool)
    returns = np.empty(indicators.shape)
    for i in range(draws):
        keys = (rng.random(n), rng.exponential(size=n), rng.random(n))
        for j, score in enumerate([raw[0], raw[1], effect, None]):
            ids = paired(score, k, *keys)
            indicators[i, j], returns[i, j] = evaluate(ids, commands)
    # Under this design each informative batch reveals the world completely.
    np.testing.assert_array_equal(returns, indicators * .5)
    delta = returns[:, 0] - returns[:, 1]
    summary = dict(task1=exact, task2=dict(
        seed=seed, draws=draws, episodes=n, queries_per_batch=k,
        numpy_version=np.__version__,
        inclusion=dict(zip(conditions, indicators.mean(axis=0).tolist())),
        expected_return=dict(zip(conditions, returns.mean(axis=0).tolist())),
        return_loss_A_minus_B=float(delta.mean()),
        paired_mc_se=float(delta.std(ddof=1)/np.sqrt(draws)),
        reversed_button_A_minus_B=float(-delta.mean()),
        effect_score_A_minus_B=0.0,
        controls="Button reversal swaps the raw score arrays exactly. Both effect-score arrays are identical. Both controls share the original draws."
    ))
    output.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(output / "matched_draws.npz", **dict(zip(conditions, indicators.T)))
    (output / "results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--draws", type=int, default=DEFAULT_DRAWS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    print(json.dumps(run(args.output, args.draws, args.seed), indent=2))
