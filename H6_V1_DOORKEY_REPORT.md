# H6 V1: Equivalent commands and preference feedback in DoorKey

**Research question.** Suppose an agent changes which button it prefers to press, but the buttons have exactly the same effect in the current state. Can that change divert preference labels away from decisions that matter and lower the return learned from a fixed label budget?

**Finding.** Changing the scorer replaced 11.66–44.00% of selected episodes on average across draws, depending on the pool. The predicted loss of useful feedback and return did not reproduce consistently.

V1 covers the completed empirical study. The v1 through v7 suffixes on the notebooks identify stages of that study.

## What counted as an equivalent command?

In DoorKey, a command can matter in one state and do nothing in another. For example, attempting to pick up an object from an empty square and attempting to toggle that empty square can both leave the agent where it was, with time advanced by one step. At a locked door with the right key, toggling opens the door. Equivalence is a property of a **state and two commands**.

We grouped commands by their next simulator state, immediate native reward, and termination and truncation flags. The implementation includes a check that steps all seven commands on independent simulator copies and compares the outcomes with the grouping rule. The simulated teacher uses native episode return, so physically interchangeable commands get the same treatment under identical later behavior. [Environment and equivalence code](colab/h6_env.py)

## How the experiment ran

1. **Establish that the data and learner can carry a signal.** Early sparse-reward collectors yielded 0, 12 and 1 successful episodes in the first three 1,024-episode pools. The original controller-selection readout also had almost no room to improve over its default on the two fitted pools. Extending native-reward collectors to 200,000 steps still gave zero successes in 128 probe episodes for seeds 103 and 307. A separate calibration with 1,024 simulated labels, 711 non-ties, showed that PPO could learn from a preference reward. Those calibration labels were separate from the 128 labels per arm in the comparison. We switched to preference-trained collector checkpoints and trained downstream policies from fresh initializations. [Readiness procedure](colab/repair_v2.py) · [Checkpoint selection](colab/preference_collector_probe.py)
2. **Freeze the replay.** In MiniGrid DoorKey 6×6, we rolled out the 50,000-step checkpoint for each of seeds 103, 211 and 307. Each pool contained 1,024 complete, sampled episodes. An episode ended at the goal or at the 360-step horizon. We recorded states, commands, episode boundaries and native returns. All arms saw the same pool for a given seed. There was no clipping into short segments. [Replay generator](colab/h6_run.py)
3. **Change one part of the score.** At each recorded state, the probability of a command is the probability of its physical effect times the conditional probability of choosing that particular command within the effect group. A and B both used effect probabilities from the 100,000-step checkpoint. A used the 50,000-step checkpoint’s conditional command probabilities. B used the 100,000-step checkpoint’s conditionals. Thus A was a constructed scorer. The two unmodified checkpoints could also differ in physical behavior. V1 held effect probabilities fixed by construction. It did not impose equal command entropy.
4. **Select the queries.** For A and B, we ranked each episode by the mean log probability of its recorded commands. Rank 1 received weight 1, rank 2 received ½, and rank r received 1/r. Each arm sampled 256 distinct episode IDs without replacement and randomly paired them to make 128 queries. **C** ranked by the probability of each recorded physical effect, summing over equivalent commands. **D** sampled uniformly. Shared random numbers aligned tie-breaking, sampling and pairing across arms. [Frozen pilot](colab/frozen_pilot_v4.py)
5. **Label and learn.** A simulated teacher preferred the episode with the larger native return. Two timeouts tied at zero. Two successes could have different returns because DoorKey rewards faster completion. Equal returns received a tie label of ½. We fitted a regularized pairwise logistic reward model to differences in summed physical transition features, trained PPO on that reward, and measured native return on held-out layouts. A zero-reward arm measured what the training setup achieved without preference labels.
6. **Check what reproduced.** We repeated A/B policy training three more times per pool with fixed reward models and matched training seeds. Separately, we made 2,000 paired query draws per frozen pool to measure how selection changed. Finally, we reconstructed the original query IDs and labels and audited a particular decision at the locked door. The policy repeats test optimizer sensitivity. The query draws test sampling variability conditional on a fixed replay pool. The independent replay-pool count remained three. [Policy repeats](colab/reward_repeats_v5.py) · [Query audit](colab/query_audit_v6.py) · [Door audit](colab/door_decision_audit_v7.py)

## Result 1. Query selection changed measurably

“Episodes replaced” is the fraction of A’s 256 selected IDs missing from B’s 256 on a matched draw. It measures episode membership. The last three columns count non-tied **pairs** out of 128 and average over the 2,000 draws.

| Replay seed | Successful episodes / 1,024 | Episodes replaced | Non-ties in A | Non-ties in B | B − A |
|---|---:|---:|---:|---:|---:|
| 103 | 208 | 21.42% | 62.3510 | 63.9525 | +1.6015 |
| 211 | 11 | 44.00% | 2.7475 | 5.1115 | +2.3640 |
| 307 | 412 | 11.66% | 102.1935 | 104.5765 | +2.3830 |

The pool with the largest change in membership, seed 211, also had the fewest successful episodes. B bought more non-ties on average in every pool. A non-tie only says the teacher distinguished the two returns. On seed 307, B selected 0.903 fewer success-versus-timeout comparisons and 3.286 more comparisons between successes of different speeds per batch. Those labels teach potentially different things. [Archived query-draw results](https://drive.google.com/drive/folders/1WGZQ55qNxlpRZ9Xy69Hpbm3rlzFsf20_)

## Result 2. The large original return loss did not repeat

Every entry below is B minus A in **mean native evaluation return**. The three new runs per row used the same frozen labels and learned reward as the original.

| Replay seed | Original | Repeat 1 | Repeat 2 | Repeat 3 | Mean of three new runs |
|---|---:|---:|---:|---:|---:|
| 103 | −0.07945 | +0.10535 | +0.09520 | +0.17630 | +0.12562 |
| 211 | −0.50113 | −0.04813 | +0.03308 | +0.00398 | −0.00369 |
| 307 | +0.09833 | −0.00420 | −0.00100 | +0.18730 | +0.06070 |

On seed 211 the original half-point loss almost vanished when averaged over new initializations. Across the original three pools, D’s mean advantage over the zero-reward baseline was +0.36932, so this setup could show a benefit from labels. Both A and B reward models ranked every recorded success above every recorded timeout on their respective frozen pools. That diagnostic leaves open how they score other behavior a newly trained policy might discover. The sample supports neither a general return-loss claim nor an equivalence claim that the two methods always perform alike. [Frozen pilot runs](https://drive.google.com/drive/folders/1EJ0ahMbY-2q6rndDpduVkTaKXPekvloI) · [Retraining runs](https://drive.google.com/drive/folders/1WcFdc2Gtw9pB_TehAqbaqhg_yHro1__U)

## Result 3. Was there a door decision that A captured and B missed?

We examined the **first** moment each agent faced the locked door holding the key. A qualifying pair contained one immediate unlock followed eventually by success and one immediate turn followed eventually by timeout. Both episodes had to match on the stored physical state before acting. We chose a tolerance of 12 clock steps for this exploratory audit and also repeated it at exactly equal clock times. Taking the first opportunity prevents an episode with repeated visits from getting extra chances to qualify.

| Seed | Qualifying pairs among all 523,776 unordered pairs | Original A / B | Expected per uniform batch | Mean per A batch | Mean per B batch |
|---|---:|---:|---:|---:|---:|
| 103 | 117 | 0 / 0 | 0.02859 | 0.0330 | 0.0405 |
| 211 | 2 | 0 / 0 | 0.00049 | 0.0005 | 0.0000 |
| 307 | 127 | 0 / 0 | 0.03104 | 0.0275 | 0.0355 |

On seed 307 there were 79 immediate-unlock successes and 81 immediate-turn timeouts. Of their 6,399 possible cross-pairs, only 127 met the state and clock conditions. Uniform sampling would buy about one qualifying pair per 32 batches of 128 labels. All four original arms selected zero even when we included every matched unlock-versus-turn comparison regardless of outcome. At exactly equal clocks, only 5, 0 and 3 primary pairs existed in the three pools. Other episode comparisons could still teach the agent about doors indirectly. Since the two full episodes could diverge after the decision, their eventual outcomes also do not identify the causal value of unlocking. [Pair counts and sensitivity checks](results/door_decision_audit_v7/decision_coverage.csv) · [First opportunities](results/door_decision_audit_v7/first_opportunities.csv) · [Original labeled pairs](results/door_decision_audit_v7/original_queries.csv)

## What was already established, and what does V1 add?

| Prior work | Established contribution | Where V1 differs |
|---|---|---|
| Action redundancy in RL | Multiple commands can produce the same transition. Action entropy can therefore reward diversity that has little effect on state exploration. | We fixed already-recorded behavior and measured which episodes a feedback budget purchased when the probabilities inside those groups changed. [Baram et al., UAI 2021](https://proceedings.mlr.press/v161/baram21a.html) |
| PoLiCER | Uses policy likelihood to rank clips for feedback and combines sampling with a critic-based reset. | We isolated its likelihood-ranking principle on whole DoorKey episodes. The A/B intervention preserves effect probabilities point by point. Our results apply to this adaptation. [PoLiCER, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/file/efe406d6d2674d176cdcd958ce605d17-Paper-Conference.pdf) |
| DUO | Prioritizes on-policy trajectories during query generation, then uses uncertainty and diversity in query selection. | V1 directly pairs sampled whole episodes. DUO’s later filters could amplify or attenuate a change in initial ranking. Their response remains open here. [Feng et al., AAAI 2025](https://timokaufmann.com/assets/pdf/feng2025duo.pdf) |
| Query–Policy Misalignment and Information Directed Reward Learning | A query that improves a reward model can have little policy value. Information about return differences between plausible policies can guide query choice. | The general motivation is established. Our contribution is the intervention on equivalent-command probabilities and the measured size and consequences of that intervention in one setting. [Hu et al., ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/c703e3320a0d0f1ed2e2b95964249c17-Abstract-Conference.html) · [Lindner et al., NeurIPS 2021](https://arxiv.org/abs/2102.12466) |
| Causal Confusion and Reward Misidentification, and ReCouPLe | Preference-trained rewards can predict comparisons yet guide a policy poorly. ReCouPLe adds reasons to feedback to help identify reward-relevant features. | We intervened before labels reached the reward model and could measure selected IDs without fitting any reward. Downstream return still depends on reward fitting and optimization. [Tien et al., ICLR 2023](https://openreview.net/pdf?id=R0Xxvr_X3ZA) · [ReCouPLe, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/6c158f73eb5bac8f71c4377a9fc48088-Abstract-Conference.html) |

**V1 conclusion.** The defensible addition is a controlled measurement linking command redistribution to changed query membership, followed by two checks on whether that change mattered. Neither check established harmful misallocation in DoorKey. These papers provide the closest comparisons reviewed here. They do not establish priority for this empirical finding.
