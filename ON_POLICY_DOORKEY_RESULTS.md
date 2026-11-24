# Full-episode on-policy DoorKey results

**The prespecified harm criterion was not met.** Across six fresh paired rollout pools, A averaged 0.33157 and B averaged 0.32299 on held-out native return. The estimated loss from switching to B was **0.00858**. The protocol required a loss of at least 0.02, a positive lower interval endpoint, and a positive mean loss for each of the three collector families. The approximate 95% interval conditional on these collectors ran from −0.33081 to +0.34798. Two pools per family leave substantial uncertainty. [Protocol and pre-collection layout amendment](ON_POLICY_DOORKEY_PROTOCOL.md) · [Primary result](results/on_policy_doorkey_full/summary.json)

## How on-policy collection was verified

Each arm ran its own command policy in a separate DoorKey simulator from reset until the goal or 360-step timeout. A used the 100k checkpoint's physical-effect probabilities and the 50k checkpoint's command probabilities conditional on those effects. B used the ordinary 100k policy. Both sampled a shared effect, then each sampled a command from its own conditional distribution. Shared random numbers coupled the runs. We logged the probabilities of the commands actually executed and scored each arm's complete episode by its own mean log probability. The two arms had equal physical-effect probabilities by construction. Command entropy was allowed to differ.

Across 6,144 paired full episodes, the two command streams differed at **673,288 of 1,683,644 paired environment steps** (40.0%). We compared the actual successor state, reward and terminal flags at every step and observed zero mismatches. Both arms reached the goal in the same 2,980 paired episodes. The change in query membership therefore occurred on physically identical candidate behavior. The conditional command probabilities came from trained checkpoints. A's combination of early and late probabilities was explicitly constructed.

There were 92 replay layouts and 100 disjoint evaluation layouts, all with initial configurations outside V1's original layout banks. The initial request for 200 unused configurations failed before collection. We recorded the revised 92/100 split in the protocol before running the experiment.

## Which feedback changed and what did the learners achieve?

Each pool had 1,024 paired episodes. For each of two independent query draws we bought 96 uniformly selected shared comparisons, then 32 comparisons per arm from the same remaining 832 physical episode IDs. Ties consumed labels. Each fitted reward trained two matched PPO initializations for 100,000 steps each. Every policy played a full evaluation episode on each of 100 held-out layouts. Each return cell below averages four policy evaluations.

| Collector | Pool | Episodes replaced among the final 64 IDs, by draw | A return | B return | A − B |
|---|---:|---|---:|---:|---:|
| 103 | 0 | 25, 22 | 0.12681 | 0.17241 | −0.04559 |
| 103 | 1 | 17, 20 | 0.36508 | 0.37338 | −0.00831 |
| 211 | 0 | 33, 28 | 0.40193 | 0.37409 | +0.02783 |
| 211 | 1 | 27, 30 | 0.37278 | 0.39384 | −0.02106 |
| 307 | 0 | 14, 12 | 0.33774 | 0.39570 | −0.05796 |
| 307 | 1 | 19, 13 | 0.38510 | 0.22851 | +0.15659 |

B was worse in two pools and better in four. The largest difference in each direction came from collector 307. The two pools for 211 also gave opposite directions. Averaging equally over the six pools gives a small positive A − B. The interval estimates pool-to-pool variation within each fixed collector family. Its effective degrees of freedom were only 1.17 because most of that variation came from 307. The 48 policies test nested optimization and label-draw variability. They do not represent 48 independent collector families. Descriptively, evaluation success rates averaged 59.33% for A and 55.67% for B. Native return, which also accounts for completion time, was the primary endpoint. [All policy evaluations](results/on_policy_doorkey_full/runs.csv)

## Interpretation

The earlier 96 + 32 archived-pool result showed a mean loss of 0.04351 using early-policy recordings rescored under A and B. That comparison and the current one use different trajectories, layouts, label draws and policies for collecting the commands. Their difference cannot be attributed solely to switching to on-policy collection. In the new test, the manipulation clearly reached both the command stream and the query batches. The data leave open whether it causes a repeatable, practically important return loss. The one-step counterexample remains an existence result for its constructed task.

[Run-all notebook](H6_On_Policy_Full_Episodes.ipynb) · [Collection and training code](colab/on_policy_doorkey.py) · [Independent log and evaluation checks](colab/audit_on_policy_doorkey.py) · [Verified pool diagnostics](results/on_policy_doorkey_full/verified_pools.csv)
