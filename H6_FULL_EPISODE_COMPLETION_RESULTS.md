# DoorKey full-episode experiment · 96 shared preferences and 32 selected preferences

**Finding.** With 96 preference pairs held fixed, the policies trained on A’s 32 additional comparisons achieved higher mean held-out return than the policies trained on B’s additional comparisons on all three archived replay pools. The mean B minus A difference was −0.04351. B had higher return in four of the nine matched optimizer repeats. The pool averages provide preliminary evidence in the predicted direction for this budget split.

## Procedure

We used the 3,072 whole episodes from the frozen V1 DoorKey 6×6 pilot, including timeouts. The simulated teacher compared native returns over the entire episodes. Within each pool we first drew 96 pairs uniformly and removed their 192 episode IDs. From the remaining 832 IDs, each arm drew 64 distinct episodes and paired them into 32 queries. A and B used the same late-checkpoint physical-effect probabilities. A used the early distribution among commands with the same effect, and B used the late distribution. The uniform arm ignored likelihood. All three arms used matched sampling and pairing randomness for the completion.

We fitted the V1 regularized pairwise reward model once per pool and arm, then used three matched PPO initializations per fit. Each of the 27 policies trained for 100,000 environment steps and played complete episodes on the original 100 held-out layouts for its pool, using matched evaluation randomness. We verified the original layout manifest against the frozen pilot’s recorded hash, the labels against archived episode returns, and the results against all 27 saved evaluation arrays. MiniGrid and Gymnasium versions matched V1. The CPU run used locally available PyTorch, NumPy and SciPy versions recorded in the design file. [Design and versions](results/v2_full_episode_completion/design.json) · [Implementation](colab/full_episode_completion.py)

## Held-out native return

| Replay pool | A | B | Uniform completion | B − A | B − A in the three training repeats |
|---|---:|---:|---:|---:|---|
| 103 | 0.40009 | 0.37479 | 0.26333 | −0.02530 | +0.02700, −0.08647, −0.01642 |
| 211 | 0.48159 | 0.41226 | 0.36189 | −0.06933 | +0.02195, +0.04297, −0.27292 |
| 307 | 0.40294 | 0.36703 | 0.41945 | −0.03591 | −0.04850, −0.07772, +0.01850 |
| **Equal-weight mean** | **0.42821** | **0.38469** | **0.34822** | **−0.04351** | |

B’s largest pool-level deficit was on 211, where it led A in two repeats and fell substantially behind in the third. Uniform completion had the highest mean on 307 and the lowest on the other two pools. [Per-policy returns and success rates](results/v2_full_episode_completion/runs.csv)

## What changed in those 32 labels?

| Pool | Non-ties in shared 96 | Non-ties in final 32, A / B / uniform | A/B episode IDs replaced out of 64 | Identical unordered pairs within the A/B completions |
|---|---:|---:|---:|---:|
| 103 | 41 | 21 / 19 / 11 | 18 | 2 |
| 211 | 3 | 2 / 4 / 2 | 37 | 3 |
| 307 | 59 | 27 / 29 / 19 | 12 | 3 |

The 96 common queries were shared by design. Some of the last 32 coincided by chance. B bought more decisive teacher labels on 211 and 307 even though its pool-average policy return was lower. Non-tie count alone therefore gives a different ordering from downstream usefulness in these pools. [Archived label counts](results/v2_full_episode_completion/label_counts.json)

## Scope

There was one draw of the 96 shared queries and one matched draw of the completions per pool. Repeating PPO tested training variability conditional on those labels. This comparison measures the downstream value of these selected batches and does not identify a particular decision that B overlooked. The design was chosen after studying these three pools. A confirmatory test would lock the protocol, label-draw replication, practically meaningful return difference and analysis before collecting fresh independent pools. [Original V1 findings](H6_V1_DOORKEY_REPORT.md) · [Run-all Colab notebook](H6_V2_Full_Episode_Completion.ipynb)
