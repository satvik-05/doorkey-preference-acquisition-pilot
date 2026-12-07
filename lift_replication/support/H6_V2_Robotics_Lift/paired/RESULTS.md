# Matched gripper-magnitude intervention in Lift

Changing the executed gripper magnitude at every step preserved the physical trajectories. For the collector that occasionally succeeded, the intervention changed approximately 2.3% of selected episode IDs and yielded essentially the same mean number of success–failure comparisons at a budget of eight labels. The original and shifted rankings had Spearman correlations above 0.998 in all three pools. This tests one weak ranking intervention. What a redistribution large enough to substantially reorder episodes would do to coverage in Lift remains untested.

## Evaluation

All 48 saved 16-episode blocks passed the analysis checks. Together they contain 768 paired episodes across six pools of 128. The A and B commands differed on all 113,489 paired steps. The simulator checks agreed on joint positions, velocities, actuator controls, solver warm-start accelerations, policy observations, reward, termination and lift success. B is an experimentally transformed stochastic collector with a known own-policy density. Its magnitude distribution is deliberately altered; this experiment does not estimate the prevalence of spontaneous drift.

| Collector | Development lifts at selected checkpoint | Evaluation lifts per pool | Mean strict pairs: A / B / sign-marginal / uniform |
|---|---:|---|---|
| 814, update 25 | 0/40 (fallback) | 0, 0, 0 | 0 / 0 / 0 / 0 |
| 927, update 100 | 2/40 | 5, 10, 8 | 0.474 / 0.476 / 0.487 / 0.907 |

Collector 927 achieved 23/384 (6.0%), slightly above the 1–5% target. Each of its pools contained successes and failures. Its primary A-minus-B differences were +0.0025, −0.0100 and +0.0035 strict pairs per batch. At least one strict pair was purchased in 39.6% of A and B batches, 40.7% of sign-marginal batches, and 61.8% of uniform batches. For a pool with j successes, uniform selection has exact expected count 8 × 2j(128−j)/(128 × 127). Averaging this expression over the three pools gives 0.904, consistent with the sampled 0.907. Both raw likelihood ranks under-covered success–failure pairs relative to uniform on all three pools. The sign-marginal score also fell below uniform on average.

The equal-weight A-minus-B estimate across all six pools was −0.00067 strict pairs per eight labels. Collector 814 contributed exactly zero to all label metrics because its replay contained no successes. It cannot independently confirm the informative collector's A/B comparison. The 2,000 matched draws per pool quantify acquisition randomness on the fixed episodes. A population-level equivalence claim would require a margin and more independently trained collectors with available successes.

This exploratory extension establishes a matched physical-behavior comparison in simulation. A claim that command redundancy generally causes little acquisition harm in Lift is unsupported. We measured query coverage for the specified transformation; downstream policy harm was not evaluated. The separate frozen DoorKey manuscript and original Lift rescoring study retain their own protocols and results.

[Protocol](PROTOCOL.md) · [Development counts](development.csv) · [Per-pool results](pool_results.csv) · [Reproduction instructions](README.md)

## Retrospective rank and concentration checks

For a base gripper magnitude x, generalize the original map to slopes 1+c below x=0.5 and 1−c above it, continuous at the join and fixed at both endpoints. Zero is the base collector; 0.75 reproduces the executed B collector. The episode-score change is exactly −(1−h) log(1+c) − h log(1−c), where h is the fraction of commands in the upper half. We reconstructed h from each archived A/B score difference and checked that h times episode length was an integer to numerical tolerance. The two intermediate settings are analytical counterfactuals on the same trajectories. Only the endpoints were executed. The acquisition audit reproduced all original endpoint and control mean counts for each pool.

Across the three pools containing both outcomes, increasing c through 0, 0.25, 0.50 and 0.75 replaced 0%, 0.61%, 1.56% and 2.31% of selected IDs relative to A. The corresponding mean success ranks were 81.21, 81.20, 81.06 and 81.04 out of 128 (rank 1 is best; equal pool weights). Mean strict pairs per batch were 0.474, 0.474, 0.476 and 0.476. The poor relative rank of successes persisted across this family of within-sign encodings. Sign-marginal scoring gave a mean success rank of 81.64. These ranks describe the selector and cannot explain why the original policy assigned low likelihood to particular successful episodes.

Conditional on pools with both outcomes, mean A-minus-B strict pairs per eight labels was −0.00133. Unconditionally it was −0.00067. Only one collector contributed informative pools. The gripper command was transformed after tanh, and the scored density includes the tanh and within-sign Jacobians. The formatter applies sign before clipping its accumulated target. Exact zero and unit gripper magnitudes are fixed points of the intervention; because every executed magnitude changed, none of those endpoints occurred. The simulator equality checks ran throughout each episode including the final successful lift step. Contact-phase counts and near-zero magnitude bins were not recorded. Full-path agreement covers realized trajectories, not the entire continuous command range.

[Dose and rank data](dose_rank_audit.csv) · [Uniform expectation and Monte Carlo error by pool](uniform_audit.csv) · [Audit script](dose_rank_audit.py)

## Exploratory duration and phase checks

All failures of collector 927 lasted 150 steps; successes lasted 28–132. Shortest-first ranking bought 3.558 strict pairs per eight labels, longest-first 0.261. Length reveals the terminal outcome in these recordings. These two directions diagnose stopping-rule leakage and are not fair deployable baselines for outcome-blind acquisition.

We re-executed all 384 A trajectories for collector 927 using archived seeds and checkpoint weights. Every replay reproduced the saved length, outcome and mean A score (absolute score tolerance 1e-9). We scored only the first 25 actions of every episode, retained the eventual full-episode binary label, and used the original acquisition and pairing keys. Successful-minus-failed mean score gaps changed from −0.451, −0.911 and −1.397 on full episodes to +1.074, +0.515 and −0.351 on the common prefix. The prefix selector bought 0.962, 1.594 and 0.580 strict pairs per batch, respectively, or 1.045 on average, versus 0.474 for full-episode likelihood and 0.907 for uniform. The prefix length was chosen retrospectively to precede the first observed success. This comparison changes both observation time and phase composition; it cannot identify idle behavior or episode length as the sole cause.

The simulator's two-finger grasp flag was active before 8.7–12.3% of successful-episode steps versus 0.7–1.0% of failed-episode steps across pools. In successful episodes, mean action log density on grasp steps was lower than on other steps in two pools and higher in the third. These are tick-weighted summaries within outcome and pool. They do not establish that contact transitions cause the deficit. Direct idling and contact-onset measurements remain open.

[Length controls](length_control.csv) · [Matched-window and grasp summaries](phase_control.csv) · [Reproduced episode summaries](phase_replay.csv)
