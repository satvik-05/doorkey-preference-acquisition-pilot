"""Re-evaluate frozen DoorKey fits under four priorities for equally valued plans."""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MODES = np.array(["neither", "key", "unlocked", "earliest", "latest"])
ORDERS = {"original": [0, 1, 2, 3, 4], "reverse": [4, 3, 2, 1, 0],
          "random": None, "goal_first": [3, 4, 2, 1, 0]}


def write_table(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def interval(values):
    half = t.ppf(.975, len(values)-1)*values.std(ddof=1)/np.sqrt(len(values))
    return (values.mean()-half, values.mean()+half)


def run():
    output = RESULTS/"tie_break_sensitivity"
    output.mkdir(exist_ok=True)
    plans = json.loads((RESULTS/"doorkey_bottleneck_planning/plans.json").read_text())
    lengths = np.array([len(plan) for plan in plans["shortest_paths"]])
    assert lengths.shape == (100,) and np.all((lengths > 0) & (lengths < 360))
    layouts = len(lengths)
    features = np.zeros((layouts, 5, 4))
    features[:, 1:, 0] = 1
    features[:, 2:, 1] = 1
    features[:, 3:, 2] = 1
    features[:, 3, 3] = 1-lengths/360
    native = np.zeros((layouts, 5))
    native[:, 3] = 1-.9*(lengths/360)
    native[:, 4] = 1-.9
    subset = set()
    with (RESULTS/"milestone_teacher/key_only_subset.csv").open() as f:
        subset.update(int(r["pool"]) for r in csv.DictReader(f))
    assert len(subset) == 19
    rows = []
    for pool in range(800, 824):
        folder = RESULTS/f"milestone_teacher/pool_{pool}"
        for arm in "AB":
            for teacher in ("native", "milestone"):
                with np.load(folder/f"{arm}_{teacher}.npz") as data:
                    weights, old, modes = data["weights"], data["returns"], data["modes"]
                scores = features @ weights
                ties = scores >= scores.max(axis=1, keepdims=True)-1e-10
                for rule, order in ORDERS.items():
                    if np.all(weights == 0):
                        assert np.all(modes == "uniform")
                        returns, success = old, old > 0
                    else:
                        if order is None:
                            prob = ties/ties.sum(axis=1, keepdims=True)
                        else:
                            chosen = np.array(order)[np.argmax(ties[:, order], axis=1)]
                            prob = np.eye(5)[chosen]
                            if rule == "original":
                                np.testing.assert_array_equal(MODES[chosen], modes)
                        returns = (prob*native).sum(axis=1)
                        success = prob[:, 3:].sum(axis=1)
                    if rule == "original":
                        np.testing.assert_allclose(returns, old, atol=1e-12, rtol=0)
                    rows.append(dict(pool=pool, arm=arm, teacher=teacher, rule=rule,
                                     native_return=returns.mean(), success=success.mean()))
    write_table(output/"per_pool.csv", rows)
    summary, subset_summary = [], []
    for rule in ORDERS:
        gap = {}
        row = dict(rule=rule)
        for teacher in ("native", "milestone"):
            by_arm = {}
            for arm in "AB":
                group = [r for r in rows if (r["rule"],r["teacher"],r["arm"])==(rule,teacher,arm)]
                assert [r["pool"] for r in group] == list(range(800,824))
                by_arm[arm] = np.array([r["native_return"] for r in group])
                row[f"{teacher}_{arm}"] = by_arm[arm].mean()
                row[f"{teacher}_{arm}_success"] = np.mean([r["success"] for r in group])
                if arm == "B" and teacher == "milestone":
                    key_only = [r for r in group if r["pool"] in subset]
                    subset_summary.append(dict(rule=rule, pools=len(key_only),
                        native_return=np.mean([r["native_return"] for r in key_only]),
                        success=np.mean([r["success"] for r in key_only])))
            gap[teacher] = by_arm["A"]-by_arm["B"]
            row[f"{teacher}_gap"] = gap[teacher].mean()
            row[f"{teacher}_lo"],row[f"{teacher}_hi"] = interval(gap[teacher])
        change = gap["milestone"]-gap["native"]
        row["change"] = change.mean()
        row["change_lo"],row["change_hi"] = interval(change)
        summary.append(row)
    write_table(output/"summary.csv", summary)
    write_table(output/"subset.csv", subset_summary)


if __name__ == "__main__":
    run()
