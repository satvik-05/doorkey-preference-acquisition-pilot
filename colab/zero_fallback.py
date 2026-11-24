"""Rescore archived native-teacher fits under alternative zero-weight policies."""
import csv
import json

import numpy as np

from tie_break_sensitivity import RESULTS, interval, write_table


def summarize_fallbacks(output):
    plans = json.loads((RESULTS / "doorkey_bottleneck_planning/plans.json").read_text())
    lengths = np.array([len(path) for path in plans["shortest_paths"]])
    assert len(lengths) == 100 and np.all((lengths > 0) & (lengths < 360))
    earliest = 1 - 0.9 * lengths / 360
    latest = 1 - 0.9
    # Three timeout plans return zero. The other two finish at the first or last possible step.
    alternatives = {
        "timeout": 0.0,
        "latest": latest,
        "uniform_plan_types": float(np.mean((earliest + latest) / 5)),
        "earliest": float(earliest.mean()),
    }
    values = {rule: {"A": [], "B": []} for rule in ["uniform_commands", *alternatives]}
    rows = []
    for pool in range(800, 824):
        for arm in ("A", "B"):
            path = RESULTS / f"milestone_teacher/pool_{pool}/{arm}_native.npz"
            with np.load(path) as fit:
                zero = bool(np.all(fit["weights"] == 0))
                assert np.all(fit["modes"] == ("uniform" if zero else "earliest"))
                assert fit["returns"].shape == earliest.shape
                if not zero:
                    np.testing.assert_allclose(fit["returns"], earliest)
                original = float(fit["returns"].mean())
            for rule, arm_values in values.items():
                value = alternatives[rule] if zero and rule in alternatives else original
                arm_values[arm].append(value)
                rows.append(dict(rule=rule, arm=arm, pool=pool, zero=zero, native_return=value))

    summary = []
    for rule, arm_values in values.items():
        gap = np.subtract(arm_values["A"], arm_values["B"])
        lower, upper = interval(gap)
        summary.append(dict(rule=rule, A=np.mean(arm_values["A"]), B=np.mean(arm_values["B"]),
                            gap=gap.mean(), lower95=lower, upper95=upper))
    historical = json.loads((RESULTS / "milestone_teacher/fresh_summary.json").read_text())
    np.testing.assert_allclose(summary[0]["gap"], historical["native_gap"]["mean"])
    write_table(output / "per_pool.csv", rows)
    write_table(output / "summary.csv", summary)


def summarize_acquisition(output):
    with (RESULTS / "doorkey_bottleneck_planning/per_arm.csv").open() as stream:
        returns = {(int(row["pool"]), row["arm"]): float(row["native_return"])
                   for row in csv.DictReader(stream)}
    contrasts = []
    for first, second in [("A", "uniform"), ("uniform", "B"), ("A", "B")]:
        gap = np.array([returns[pool, first] - returns[pool, second] for pool in range(700, 712)])
        lower, upper = interval(gap)
        contrasts.append(dict(first=first, second=second, mean=gap.mean(), lower95=lower, upper95=upper))
    write_table(output / "acquisition_contrasts.csv", contrasts)


if __name__ == "__main__":
    output = RESULTS / "zero_fallback"
    output.mkdir(exist_ok=True)
    summarize_fallbacks(output)
    summarize_acquisition(output)
