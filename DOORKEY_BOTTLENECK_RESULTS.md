# When equivalent waiting commands divert preference feedback in DoorKey

**We observed a full-episode, on-policy failure case for a model-based preference learner.** On 12 independent replay pools, changing the collector’s choice among equivalent waiting commands lowered the planner’s mean held-out native return from **0.9691 to 0.3366** at the same 128-label budget. Replacing one missed comparison restored its performance in all eight eligible pools.

The primary experiment used the original project’s reward model and PPO learner on 16 other pools. Its estimated loss was **0.0255**, with a 95% interval crossing zero. It failed its prespecified return-harm criterion. Both studies found a loss of success-versus-timeout comparisons. The learner determined whether losing those comparisons produced a repeatable loss in return.

## What the collectors did

Both collectors played native MiniGrid DoorKey 6×6 from reset to the goal or the 360-step timeout. They navigated toward the key, the door and the goal. At each opportunity to pick up the key or unlock the door they attempted the progress action with probability 1/4,096. Otherwise they waited by executing a native command with the same physical effect as the done command at that particular state. This deliberately produces many incomplete episodes. Whether an episode succeeds emerges during collection.

A and B differed only while waiting **at the key**. A spread its waiting probability uniformly across equivalent commands. B assigned 99.9% of that conditional probability to the done command. Both used the concentrated split at the door. Each arm sampled and executed its **own** commands, with common random numbers for the physical choices. Each scored its full episodes by the mean log probability of the commands it had actually chosen. Their physical-effect probabilities were identical. Full command entropy changed.

In the PPO experiment we recorded 16,384 paired episodes and checked all 5,890,978 paired steps. The streams differed at 4,204,588 commands (71.4%), with zero differences in next state, native reward or terminal flags. While waiting at the key, A chose done on 25.01% of steps and B on 99.90%. There were 1,389 episodes that picked up the key, 64 that unlocked the door and 59 that reached the goal.

## Where the labels went

Here all 128 comparisons were allocated by the selector. Each arm drew 256 distinct episode IDs by inverse likelihood rank and paired them randomly. Every arm used common random keys and the same full-episode native-return teacher. The earlier 96 + 32 experiment had a different allocation.

Among the 59 successful episodes in the PPO pools, the median likelihood rank was **38 under A** and **1,021 under B**, out of 1,024 per pool (rank 1 is highest, average rank for ties). A timeout with repeated done commands accumulated high average log likelihood under B. A successful path also contained two low-probability progress actions. Under A, using several interchangeable waiting commands lowered the likelihood of the otherwise identical stalled behavior.

| Query or return metric | PPO study, 16 pools | Planning study, 12 separate pools |
|---|---:|---:|
| Successful replay episodes across pools | 59 | 41 |
| Success-versus-timeout labels, A | 55 | 34 |
| Success-versus-timeout labels, B | 2 | 4 |
| Success-versus-timeout labels, uniform | 6 | 6 |
| Success-versus-timeout labels, physical-effect score | 2 | 3 |
| Native return, A / B | 0.02936 / 0.00388 | 0.96910 / 0.33661 |
| Mean paired loss from switching to B | **0.02548** | **0.63249** |
| Paired 95% interval for the mean | −0.02554 to 0.07650 | 0.33566 to 0.92932 |
| Pools favoring A / favoring B / tied | 11 / 4 / 1 | 8 / 0 / 4 |

The physical-effect scorer produced identical query IDs across the two command policies. It still selected few revealing pairs because actual pickup and unlocking were also rare physical choices under the collector. In this regime, marginalizing equivalent commands removed the sensitivity without restoring high label efficiency. The demonstrated harm is relative to A. For the planner, uniform minus B had a 95% interval of −0.0939 to +0.2503.

![Paired native-return differences by replay pool for the PPO and planning experiments](results/doorkey_bottleneck/paired_returns.png)

Each blue point is an independent replay pool. Diamonds and error bars show means and paired 95% Student intervals. The panels have separate vertical scales. Positive differences indicate lower return under B.

## Primary PPO experiment

The reward learner fitted V1’s transition features to the 128 full-episode preference labels, including ties. For each arm and pool we trained two matched PPO initializations from scratch for 100,000 steps each and tested each on 100 held-out full episodes. We computed the difference within each pool before averaging. Bit-identical rewards with identical training and evaluation seeds shared a run. There were 106 distinct PPO fits.

A’s average advantage exceeded the 0.02 minimum chosen before collection, but the interval included zero (two-sided sign test p = 0.1185). Pool 13 had a +0.38371 difference. The median pool difference was +0.00256. Both learned policies had low success rates overall, **6.56% under A and 0.94% under B**. A single revealing label also failed to rescue PPO reliably. Across the 14 eligible pools the restored-minus-sham mean was −0.00386. The primary procedure supplies clear acquisition evidence and inconclusive evidence of practical return harm. [Fixed PPO protocol](DOORKEY_BOTTLENECK_PROTOCOL.md) · [All pool outcomes](results/doorkey_bottleneck/pool_results.csv) · [PPO summary](results/doorkey_bottleneck/summary.json)

## Independent planning experiment

We added this secondary experiment after seeing the primary acquisition counts and some early PPO results. We fixed its learner, sample size, outcomes and decision rule before generating any of its 12 new pools. It reused the collector design and used a separate held-out layout bank. Because the pools, evaluation layouts, reward features and optimizer differ, the two estimated effect sizes cannot by themselves identify which change accounts for their difference. [Planning protocol](DOORKEY_PLANNING_CONTROL_PROTOCOL.md)

The planner knows DoorKey’s transition dynamics and knows that reaching the goal and time remaining are candidate terminal reward features. It learns their two coefficients from preference labels. It searches a state graph over all seven commands, including picking up, dropping and using the key. Optimal routes on the 100 held-out layouts required **7–18 native actions**. For the fitted terminal reward it compares earliest completion, latest completion and timeout. It executes the chosen plan in the simulator. With a flat fitted reward it samples uniformly from the native actions. Collection used the native simulator with unused pixel crops disabled. We re-executed a fixed trajectory sample and every success with stock observations.

A provided decision-relevant evidence in all 12 pools. B provided it in four. In those four, both planners reached the same held-out return. In the other eight the B planner lacked a revealing label and the A planner performed better. The native-return comparison passed the prespecified planning criterion (two-sided sign test p = 0.0078125). The planner is given a stronger reward prior and transition model than PPO, and a different default policy for an indifferent learner could change its native return.

We therefore also tested equally weighted teachers with opposite preferences over the very same outcomes. A fixed uninformed policy’s positive and negative native returns cancel in this diagnostic. The mean signed-return advantage remained **0.32303**, with a 95% interval of **0.17145 to 0.47462**. The opposite teacher is a diagnostic. The headline 0.63249 difference uses the native DoorKey teacher alone. [Results by pool and arm](results/doorkey_bottleneck_planning/per_arm.csv) · [Planning summary](results/doorkey_bottleneck_planning/summary.json)

### Equal-budget restoration

When B bought only ties and A bought a success-versus-timeout comparison, we kept 127 of B’s labels and replaced one pair with an eligible A pair. The sham replaced the same slot with a fresh timeout-versus-timeout comparison. All sets still contained 128 labels with 256 distinct episode IDs. In the eight eligible planning pools, native return averaged **0.96910 after restoration and 0.02037 after sham replacement**, a paired gain of **0.94873**. This directly connects missing evidence to the planner’s performance in these pools. The restoration uses outcome knowledge and is a mechanism test, not a deployable oracle-free sampler.

## Scope and reproduction

This establishes an empirical **existence case** for harm on full, on-policy, multi-step trajectories. The collectors were deliberately made slow at two consequential actions, and the change in waiting-command probabilities was imposed. In the earlier test using checkpoint-derived command preferences, a reliable return loss remained unestablished. [Ordinary checkpoint experiment](ON_POLICY_DOORKEY_RESULTS.md)

Both studies ran locally on CPU. The notebooks include the protocols, sources and original layout identifiers. The audits reconstruct query labels, check command probabilities and verify the reported evaluation statistics from the saved arrays. [PPO notebook](H6_DoorKey_Bottleneck_Stress.ipynb) · [Planning notebook](H6_DoorKey_Planning_Control.ipynb) · [PPO verification](results/doorkey_bottleneck/verification.json) · [Planning verification](results/doorkey_bottleneck_planning/verification.json)
