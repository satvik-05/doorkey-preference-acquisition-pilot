# Do sparse PPO rewards or ties between timeouts explain the DoorKey findings?

## Study design and timing

We fixed the baseline, two teachers, expanded planner, primary contrast and fresh pool IDs before milestone relabeling. A local dated SHA-256 receipt records the two design files. This is an internal analysis plan; it has no external registration. The original twelve planning pools informed the design and remain exploratory. All 24 new teacher-test pools entered the analysis. The following studies ran on local CPU. [Follow-up protocol](FOLLOWUP_PROTOCOL_20261124.md) · [Grid protocol](ENTROPY_GRID_PROTOCOL_20261124.md) · [Timestamp and hashes](FOLLOWUP_PROTOCOL_RECEIPT.json)

## Native-reward PPO

All 32 distinct historical PPO training seeds ran for 100,000 steps apiece with native reward. We matched the original optimizer, layout banks and corresponding evaluation seeds and checked the historical source hashes and package versions. Each trained policy played 100 held-out episodes. Intervals below condition on the fixed evaluation layouts. For the native-only mean the independent unit is the training seed; for comparisons with preference arms we average the two repeats in each original replay pool before computing the 16-pool paired interval.

| Endpoint | Estimate | 95% Student interval |
|---|---:|---:|
| Native-reward return | 0.19168 | [0.12167, 0.26169] |
| Native minus preference arm A | 0.16232 | [0.09882, 0.22581] |
| Native minus preference arm B | 0.18779 | [0.11573, 0.25986] |

Mean native success was 33.25%. Ten of 32 seeds returned zero, 13 returned at most 0.03, the median was 0.13435 and the maximum was 0.55205. These results establish average headroom under direct native reward alongside substantial seed-level difficulty. The historical A-minus-B PPO comparison remains inconclusive. The calibration does not isolate the optimizer as the cause of the planner/PPO difference. [Per-seed values](results/matched_native_baseline/seeds.csv) · [Summary](results/matched_native_baseline/summary.json)

## Teacher comparison

The values in this section use the original decision rule. A subsequent retrospective analysis recovered every original return and showed that prioritizing earliest goal completion eliminates the milestone-teacher gap. Uniform random choice among maximizing plan types gives a gap of 0.5264. The 19 key-only B fits left goal value unidentified. [All four tie priorities](results/tie_break_sensitivity/summary.csv) · [Revised interpretation](MANUSCRIPT.md)

Changing the zero-weight fallback in the native-teacher analysis gave A-minus-B gaps of 0.7180 for the original uniform commands, 0.7268 for timeout, 0.6518 for latest completion, 0.5665 for uniform choice among five plan types, and zero for earliest completion. One A fit and 19 B fits triggered the fallback. The acquisition comparison on the earlier 12 pools gave A minus uniform 0.5543 [0.2434, 0.8652] and uniform minus B 0.0782 [−0.0939, 0.2503]. [Native fallbacks](results/zero_fallback/summary.csv) · [Acquisition contrasts](results/zero_fallback/acquisition_contrasts.csv)

The subsequent check on the 24 later pools used a newly evaluated uniform acquisition arm. A minus uniform was 0.3992 [0.1955, 0.6030], with ten wins, no losses and 14 ties (two-sided exact sign p = 0.00195). Uniform minus B was 0.3188 [0.1243, 0.5133] in the secondary comparison, with eight wins, no losses and 16 ties. The protocol was pushed before evaluating uniform. A and B had already been inspected. [Protocol](UNIFORM_REPLICATION_PROTOCOL.md) · [All pool contrasts](results/uniform_replication/contrasts.csv)

The native teacher ties two timeouts. The milestone teacher prefers the timeout reaching the higher stage: neither milestone, key picked up, door unlocked. Both teachers prefer success over timeout and faster over slower success. Both fits use the same four features, candidates, tie-breaking rule, frozen pair IDs and native evaluation metric. Each arm has 128 judgments per pool. A spreads waiting-command mass at the key; B concentrates it. Positive A minus B indicates lower native return under B.

| Fresh pools, equal weight | A | B | A minus B [95% paired interval] |
|---|---:|---:|---:|
| Native teacher | 0.92893 | 0.21094 | 0.71800 [0.53918, 0.89682] |
| Milestone teacher | 0.92872 | 0.20190 | 0.72682 [0.54582, 0.90783] |

The prespecified change in the return gap was **+0.00883 [0.00581, 0.01184]**. Giving credit for partial progress left the large gap intact and widened it slightly. In the old twelve pools the exploratory estimate was +0.01358 [0.00579, 0.02136]. The two estimates use separate replay pools on the existing layout banks.

Across the 24 fresh pools, A's strict comparisons rose from 77 to 1,281. B's rose from 6 to 191. All 185 newly strict B comparisons preferred *key only* over *neither*. A gained 1,202 comparisons of that type, one unlock-versus-neither and one unlock-versus-key. Neither arm bought a success-versus-unlocked-timeout comparison. The same replay pools contained 94 successful episodes in total.

Under the richer teacher, B selected a key-only timeout plan on all 100 evaluation layouts in 19 pools, and earliest success in the other five. Under the native teacher it used the uniform default in those same 19 pools. A chose the key-only plan in one pool and earliest success in 23. The reward for key-only behavior under native evaluation is zero. The small widening is consistent with replacing occasional chance successes under the uniform default with deliberate stops after pickup. This result concerns the specified milestone order, feature class and tie-breaker. Other rationales, denser supervision or other planners can yield different outcomes. [Fresh per-arm results](results/milestone_teacher/fresh.csv) · [Fresh summary](results/milestone_teacher/fresh_summary.json) · [Exploratory results](results/milestone_teacher/exploratory.csv)
## Dose response and matched command entropy

Each progress rate used 12 pools of 1,024 complete physical episodes. Within rate, all concentrations and both designs shared physical draws and query randomness. We stepped the native simulator to tabulate every route edge on each replay layout and to verify every candidate waiting alias at those states. We then sampled the on-policy effect and conditional command draws on that transition table. The clock, terminal flag and command log probability determine each full-episode score. Fixed examples and an available success in pool 900 were re-executed in stock MiniGrid across all cells and arms. The native two-feature planner was fitted for every batch. The permutation implementation check passed.

Each entry below is mean A-minus-B native return, first for the original concentration intervention and then for the matched early-versus-late intervention. The latter places concentration early for B and late for A and matches the expected entropy per visited decision. Because it changes the intervention as well as matching entropy, comparison between the two designs cannot identify an entropy mediation effect.

| Gate progress probability | Observed goal rate | c = 0.50 | c = 0.75 | c = 0.95 | c = 0.999 |
|---|---:|---:|---:|---:|---:|
| 1/4,096 | 0.43% | 0 / 0 | 0 / 0 | +0.080 / −0.080 | +0.795 / −0.080 |
| 1/1,024 | 4.98% | 0 / 0 | 0 / 0 | 0 / 0 | +0.079 / 0 |
| 1/256 | 40.27% | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| 1/64 | 97.36% | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

At the most extreme original setting, A bought strict feedback in 12 of 12 pools and B in two; the mean native return gap was +0.7953. At the same concentration and a fourfold higher progress probability, only one pool differed. Every zero in the table means both arms bought a revealing comparison in all twelve pools; query choices and counts can still differ. The two negative matched entries reflect the same pool at two concentrations. Their paired intervals both include zero. No matched cell showed positive mean A-minus-B return. These are descriptive, correlated cells with one query draw per pool and no multiplicity-adjusted inference. A practical threshold between tested settings has not been estimated.

All 16 cells were feasible under the prespecified match. The maximum absolute entropy discrepancy under primary weighting was 1.23 × 10⁻¹³ nats per decision or less. With settings held fixed, the largest absolute discrepancies were 0.0559 under equal-episode weighting (estimated from sampled episodes) and 0.2045 under equal weighting of reachable physical state-time points. The matching guarantee applies to the primary occupancy measure. [All cell estimates and intervals](results/entropy_grid/cells.csv) · [Per-pool counts, concentrations and sensitivity measures](results/entropy_grid/per_pool.csv)
