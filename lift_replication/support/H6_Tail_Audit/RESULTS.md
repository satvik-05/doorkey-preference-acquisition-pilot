# Matched-duration tail audit

## Lift

The same collector generated 384 episodes in three disjoint pools. The replay check reproduced every recorded outcome, length and full-episode score. Each cell below is the expected number of success–failure comparisons among eight purchased labels. Acquisition and random matching are integrated numerically. The early and late duration cells average 128 paired assignments of observed success durations to failures within each pool. Success scores stay fixed.

| Pool | Successes / 128 | Full | Failure first window | Failure last window | Uniform | First 25 of every episode |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 5 | 0.427 | 0.810 | 0.297 | 0.605 | 0.974 |
| 2 | 10 | 0.549 | 0.784 | 0.513 | 1.161 | 1.561 |
| 3 | 8 | 0.424 | 0.560 | 0.400 | 0.945 | 0.565 |
| Equal-pool mean | | 0.467 | 0.718 | 0.404 | 0.904 | 1.033 |

The first and last failure windows had identical lengths by construction. Relative to full scoring, using the early portion gained 0.251 mixed pairs per eight labels on average. Using the late portion lost 0.063. Early scoring closed about 57% of the observed 0.437 gap to uniform, leaving 0.186 pairs per batch. This is a descriptive comparison of scoring rules. Only pool 1 reached the uniform benchmark with failure-prefix truncation. The first-25 selector also changes success scores and answers a different question.

Every failed episode lasted 150 steps. Mean failure log density rose from first 50 to last 50 by 2.12, 1.77 and 2.88 in pools 1–3. Successes had mixed directions. Only 1, 2 and 1 successful episodes respectively were long enough for two disjoint 50-step windows. The largest change in purchases came from scoring the early portion of failures in this collector. They do not establish physical idling, policy-return harm, or generalization across collectors.

## DoorKey

For 128 labels per 1,024 episodes, the later 24 pools gave full A/B means of 3.248/0.323 mixed pairs, first-window means of 3.449/0.327, last-window means of 3.013/0.327 and uniform 0.975. The earlier 12 pools gave 2.860/0.282, 3.061/0.284, 2.713/0.284 and 0.851 respectively. The calculation averages query draws exactly up to quadrature tolerance, conditional on one matched duration assignment per pool. A and B share a physical trajectory and stopping time. B's deficit survives both windows. The evidence favors retaining separate interpretations of the two tasks.

The 128 Lift inclusion probabilities summed to 15.999999999999996. In 200,000 independent simulated draws, inclusion frequencies at ranks 1, 34, 64 and 128 were 0.98227, 0.11951, 0.06486 and 0.03256, versus integrated probabilities 0.98214, 0.11862, 0.06473 and 0.03286. The query endpoint also uses joint inclusion probabilities. The draws validate the calculation and do not count as additional replay pools.

This was an exploratory reanalysis of existing data. The phase_precision simulation explores paired first-window minus full differences under assumed normal between-pool and between-collector variation. It is a planning sensitivity analysis for the secondary endpoint. Independent-collector replication and sizing for the primary full-versus-uniform contrast remain open.

