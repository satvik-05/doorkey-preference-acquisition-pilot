"""Rebuild Figure 1 from the original PPO and planner pool returns."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tie_break_sensitivity import interval


def main():
    results = Path(__file__).resolve().parents[1] / "results"
    with (results / "doorkey_bottleneck/pool_results.csv").open() as stream:
        ppo = [float(row["A_minus_B"]) for row in csv.DictReader(stream)]
    with (results / "doorkey_bottleneck_planning/per_arm.csv").open() as stream:
        returns = {(int(row["pool"]), row["arm"]): float(row["native_return"])
                   for row in csv.DictReader(stream)}
    planner = [returns[pool, "A"] - returns[pool, "B"] for pool in range(700, 712)]
    figure, axes = plt.subplots(1, 2, figsize=(8.4, 3.1), layout="constrained")
    figure.suptitle("A minus B", fontsize=16, fontweight="bold")
    for axis, title, values in zip(axes, ("PPO", "Known-dynamics planner"), (ppo, planner)):
        values = np.asarray(values)
        pools = np.arange(1, len(values) + 1)
        mean = values.mean()
        low, high = interval(values)
        axis.axhline(0, color="#829198", linewidth=0.9)
        axis.scatter(pools, values, s=18, color="#245068", zorder=3)
        axis.errorbar(pools[-1] + 2, mean, yerr=[[mean - low], [high - mean]],
                      fmt="D", markersize=5, capsize=3, color="#984d24", zorder=3)
        ticks = [1, 4, 8, 12] + ([16] if len(pools) == 16 else [])
        axis.set_xticks([*ticks, pools[-1] + 2], [*map(str, ticks), "Mean"])
        axis.set_xlabel("Replay pool")
        axis.set_title(title, fontsize=11)
        axis.margins(x=0.07, y=0.13)
        axis.spines[["right", "top"]].set_visible(False)
    axes[0].set_ylabel("Native return difference")
    figure.savefig(results / "doorkey_bottleneck/paired_returns.png", dpi=210)
    plt.close(figure)


if __name__ == "__main__":
    main()
