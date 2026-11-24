"""Native reward calibration on every historical bottleneck PPO seed."""
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from scipy.stats import t

from diagnose_v1 import probe
from full_episode_completion import digest
from h6_run import npz, readnp, savejson
from repair_ppo import blocks

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "results/doorkey_bottleneck"
OUT = ROOT / "results/matched_native_baseline"


def run(job):
    row, train, evaluation = job
    torch.set_num_threads(1)
    seed = int(row["training_seed"])
    folder = OUT / str(seed)
    folder.mkdir(exist_ok=True)
    path = folder / "evaluation.npz"
    if not path.exists():
        policy = blocks(seed, train, folder, False, range(4))
        values = probe(policy, int(row["eval_seed"]), evaluation, 1)
        npz(path, native=values, layouts=evaluation)
    saved = readnp(path)
    np.testing.assert_array_equal(saved["layouts"], evaluation)
    values = saved["native"]
    assert values.shape == (100,) and np.all((values >= 0) & (values <= 1))
    return {k: int(row[k]) for k in ("pool", "repeat", "training_seed", "eval_seed")} | dict(
        native_return=float(values.mean()), success=float(np.mean(values > 0)))


def interval(values):
    mean = np.mean(values)
    radius = t.ppf(.975, len(values)-1) * np.std(values, ddof=1) / np.sqrt(len(values))
    return dict(mean=float(mean), interval95=[float(mean-radius), float(mean+radius)])


if __name__ == "__main__":
    manifest = ROOT / ".validation/door_v4_original/source_v1_manifest.json"
    assert digest(manifest) == json.loads((OLD / "collection_design.json").read_text())["manifest"]
    bank = json.loads(manifest.read_text())["bank"]
    OUT.mkdir(exist_ok=True)
    rows = list(csv.DictReader((OLD / "runs.csv").open()))
    selected = [r for r in rows if r["arm"] == "A"]
    assert len(selected) == len({r["training_seed"] for r in selected}) == 32
    with ProcessPoolExecutor(4) as ex:
        result = list(ex.map(run, [(r, bank[0], bank[4]) for r in selected]))
    with (OUT / "seeds.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=result[0])
        writer.writeheader()
        writer.writerows(result)
    scores = [r["native_return"] for r in result]
    summary = dict(native=interval(scores), median=float(np.median(scores)),
                   success=float(np.mean([r["success"] for r in result])))
    for arm in ("A", "B"):
        baseline = {int(r["training_seed"]): float(r["native_return"]) for r in rows if r["arm"] == arm}
        summary["native_minus_"+arm] = interval([np.mean([r["native_return"]-baseline[r["training_seed"]]
            for r in result if r["pool"] == p]) for p in range(16)])
    savejson(OUT / "summary.json", summary)
    print(summary, flush=True)
