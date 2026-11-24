# Equivalent waiting commands can divert full-episode preference feedback in DoorKey

**Narla Vishvesh, Jangala Satvik and G Vikas Reddy**

## Abstract

A policy can change how likely its recorded commands look while preserving every physical outcome a preference teacher observes. We ask whether a sampler that prioritizes high-likelihood behavior can consequently spend a fixed feedback budget on less useful episodes and produce a worse policy. We study complete, on-policy trajectories in MiniGrid DoorKey. Two collectors sample their own native commands while sharing the same physical effects. In an initial checkpoint-based study, query membership changed, but downstream return differences were inconclusive. We then constructed a rare-progress regime. Across 16 replay pools, a collector that spread its waiting probability across equivalent commands yielded 55 success-versus-timeout comparisons, compared with two when it concentrated that probability on one command. The primary PPO learner showed a mean paired return difference of 0.0255 (95% interval −0.0255 to 0.0765). A secondary experiment with a known-dynamics planner on 12 fresh pools found a difference of 0.6325 (0.3357 to 0.9293) at the same 128-label budget. Replacing one tied comparison restored planner performance in all eight eligible pools. We derive a finite-budget lower bound of 0.5432 on expected planner return loss conditional on the recorded planning pools. A separate construction gives a lower bound of 0.3936 before replay collection. These results identify circumstances in which command likelihood suppresses available preference evidence. The frequency and downstream cost of this mechanism under ordinary policy training remain open.

## 1. Introduction

Consider a DoorKey agent facing a key. It can pick up the key, attempt to walk into it, or issue the native *done* command. Walking forward is blocked and *done* advances the clock. In this particular state those last two commands have the same effect. If an agent spends most of an episode waiting, a recording in which it repeatedly chose its most probable waiting command can have a high average command likelihood. An episode in which it actually picked up the key, unlocked the door and reached the goal can score lower. A teacher who sees outcomes would prefer the successful episode, provided it ever appears in a query.

This is a question about access to evidence. Realigning feedback with a current policy can be valuable when a replay buffer contains outdated behavior. Here we examine a different circumstance. Even when each episode comes from the very policy used to score it, a command probability measures both the probability of a physical effect and the probability of expressing that effect with a particular command. The second component can change which episodes reach the teacher.

We investigate three links separately. Does the command change preserve the physical trajectories? Does it alter the comparisons the teacher receives? Do the resulting labels change held-out native return? The third link depends on the learner. A planner with known dynamics can exploit a single preference that distinguishes reaching the goal from timing out. PPO must also discover and execute a useful sequence under a learned reward. We report results for both.

## 2. Related work

PoLiCER prioritizes segments using their mean action log likelihood under the current policy and inverse-rank sampling. Its online algorithm also resets learned components. Our experiment adapts the acquisition rule to whole episodes so that teacher labels include the terminal outcome. The tested intervention concerns that rule; evaluating the full PoLiCER algorithm on its published tasks would be a separate experiment. DUO also uses likelihood to prioritize candidate trajectories and applies further uncertainty and diversity criteria. Those later filters could change which comparisons reach the teacher. [Heo et al., PoLiCER, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/file/efe406d6d2674d176cdcd958ce605d17-Paper-Conference.pdf) · [Feng et al., DUO, AAAI 2025](https://ojs.aaai.org/index.php/AAAI/article/download/33824/35979)

Baram et al. showed why redundant actions can make action entropy an unreliable measure of physical exploration. Hu et al. showed that queries useful for reward estimation can have little value for policy improvement. We combine these concerns in a controlled comparison that holds the physical evidence available in replay fixed and follows the effect of a command redistribution through query selection to native return. [Baram et al., UAI 2021](https://proceedings.mlr.press/v161/baram21a.html) · [Hu et al., ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/c703e3320a0d0f1ed2e2b95964249c17-Abstract-Conference.html)

Tien et al. documented reward misidentification even when held-out preference predictions appear accurate. ReCouPLe uses reasons accompanying preferences to address causal confusion in reward learning. In our planning experiment the reward class contains the native utility, and a strict label suffices to choose an optimal route. This design lets us identify a failure earlier in the pipeline: a revealing comparison was available but never purchased. Reward misidentification remains a possible issue for the less constrained PPO pipeline. [Tien et al., ICLR 2023](https://openreview.net/pdf/f41368bc311fd0e894120cf88134acdbc361ec94.pdf) · [Hwang et al., ReCouPLe, ICLR 2026](https://openreview.net/pdf/bee3581fd2d733a7a21f347ea821ebe3aa251802.pdf)

## 3. Environment, intervention and feedback budget

**Physical equivalence.** Let s include the layout, agent position and orientation, inventory, mutable door and key state, and clock. Commands are equivalent at s when stepping them gives the same successor state, immediate reward, termination and truncation flags. The deterministic simulator permits direct comparison from cloned states. Let C be the equivalence class of a logged command a. A policy assigns mass m(C | s) to the effect and conditional probability q(a | s,C) to the individual command. Its contribution to the episode score is

```text
log π(a | s) = log m(C | s) + log q(a | s,C).
episode score = sum of logged command log probabilities / episode length.
```

Matching m at every state allows the two collectors to draw a common physical effect, then execute a command drawn from their own conditional distribution. Each arm runs a separate simulator from reset until the native goal or the 360-step timeout. This coupling preserves each policy's on-policy distribution and permits a stepwise equality check. The intervention allows full command entropy to change.

**Teacher.** A timeout has utility zero. Reaching the goal at step t gives utility 1 − 0.9t/360. The simulated teacher compares these utilities for two complete episodes. Two timeouts tie. Two successes tie if they finish at the same step; otherwise the faster one wins. A tie consumes one label. The fitted reward receives the pairwise judgment, with ties encoded as ½. Numerical native rewards supply the oracle and the evaluation endpoint. No human labels were collected.

**Acquisition.** Each bottleneck pool contains 1,024 complete episode IDs. The selector orders them by descending mean log likelihood, breaking tied scores randomly. It draws 256 distinct IDs without replacement with weight 1/r for rank r, then randomly pairs them to spend 128 labels. We couple the sampling and pairing keys across arms. Uniform acquisition gives every ID the same weight. A physical-effect control scores the logged effect using only m(C | s). Under this control the two policies must select identical IDs when given the same random keys.

## 4. Experimental sequence

### 4.1 Checkpoint-derived command changes

An exploratory fixed-replay pilot changed the likelihood scorer and replaced 11.66–44.00% of the selected episodes across three pools. The predicted loss of useful labels and return did not reproduce consistently. A subsequent paired on-policy experiment used three trained collector families and two fresh pools per family. A combined the 100,000-step checkpoint's effect probabilities with the 50,000-step checkpoint's within-effect command probabilities. B used the 100,000-step checkpoint throughout. Each arm bought 96 shared uniformly sampled comparisons and 32 additional selected comparisons. Across 1,683,644 paired steps, 673,288 commands differed, with zero observed successor, reward or terminal-flag mismatches. The mean held-out A minus B return was 0.00858, with an approximate 95% interval of −0.33081 to 0.34798 conditional on these collector families. This motivated testing a specific mechanism under controlled scarcity. The later studies also changed the budget allocation, so comparisons across studies cannot isolate the effect of scarcity alone. [Exploratory pilot](H6_V1_DOORKEY_REPORT.md) · [On-policy checkpoint study](ON_POLICY_DOORKEY_RESULTS.md)

### 4.2 Primary bottleneck experiment with PPO

A route controller navigated toward the key, door and goal. At each opportunity to pick up the key or unlock the locked door it attempted progress with probability 1/4,096. Otherwise it executed an equivalent waiting command and could try again on the next step. At the key, A divided its waiting probability uniformly among equivalent commands. B assigned 99.9% to *done*. At the door both used the concentrated split. All successes and timeouts entered replay. The collector deliberately makes progress rare; its success rate is an experimental condition.

We generated 16 independent pools. For each arm we fitted a regularized linear pairwise reward on whole-episode sums of transition features, then trained PPO from scratch for 100,000 steps under that reward with two matched training seeds. Each trained policy played 100 held-out episodes. We averaged repeats within each pool before computing the paired mean and 95% Student interval across pools. The prespecified practical-harm criterion required a mean A minus B of at least 0.02, a positive lower interval endpoint and more success-versus-timeout comparisons under A. [Primary protocol](DOORKEY_BOTTLENECK_PROTOCOL.md)

### 4.3 Secondary experiment with a known-dynamics planner

After inspecting the acquisition counts and some early PPO evaluations, we specified the planner experiment before generating its 12 independent pools. It used the same collectors and budget, with a separate bank of 100 held-out layouts. The planner knows the dynamics and fits two unconstrained terminal reward coefficients by regularized pairwise logistic regression. A timeout has feature vector (0, 0). A success at t has features (1, 1 − t/360). The planner compares earliest success, latest success and timeout under the fitted utility. When all weights are zero it samples uniformly from the seven commands. Shortest routes on the evaluation layouts required 7–18 commands. We executed each chosen policy in the simulator. Native re-execution checked a fixed sample from every replay shard and every successful trajectory. [Planning protocol](DOORKEY_PLANNING_CONTROL_PROTOCOL.md)

## 5. Results

| Outcome | Primary PPO study | Secondary planning study |
|---|---:|---:|
| Independent pools | 16 | 12 |
| Successful episodes in replay | 59 of 16,384 | 41 of 12,288 |
| Success-versus-timeout comparisons under A / B | 55 / 2 | 34 / 4 |
| Same comparisons under uniform / effect-only acquisition | 6 / 2 | 6 / 3 |
| Mean held-out native return under A / B | 0.02936 / 0.00388 | 0.96910 / 0.33661 |
| Mean A minus B [paired 95% interval] | 0.02548 [−0.02554, 0.07650] | 0.63249 [0.33566, 0.92932] |
| Pools favoring A / B / tied | 11 / 4 / 1 | 8 / 0 / 4 |
| Two-sided sign-test p, excluding ties | 0.1185 | 0.0078 |

During PPO-study collection, 4,204,588 commands differed across 5,890,978 paired steps. Successor state, native reward and terminal flags agreed at every step. The median rank of a successful episode shifted from 38 under A to 1,021 under B in a list of 1,024. The same successful physical behavior was available in both arms. Under B, repeatedly choosing the dominant waiting command made timeouts highly likely under the episode scorer.

**Downstream return.** The primary PPO comparison missed its prespecified criterion. Both policies had low held-out success rates (6.56% under A and 0.94% under B), and the median paired return difference was 0.00256. The planning experiment met its prespecified criterion. A bought a revealing comparison in all 12 pools; B did so in four. The two planners performed identically in those four. In the other eight B had only ties. Uniform minus B planning return had a 95% interval of −0.0939 to 0.2503. The measured performance loss is relative to A. The effect-only score removed sensitivity to command identity but still gave rare physical progress actions low likelihood.

![Each point is a paired native-return difference for one replay pool. Diamonds and bars show the mean and paired 95% interval. The vertical scales differ between panels.](results/doorkey_bottleneck/paired_returns.png)

**Restoring one comparison.** In eligible pools we kept 127 of B's comparisons and replaced the remaining pair with an A success-versus-timeout pair. A sham intervention replaced the same slot with a fresh timeout-versus-timeout pair. Both retained 256 distinct episode IDs. Across eight eligible planning pools, restored and sham native returns averaged 0.96910 and 0.02037. Across 14 eligible PPO pools the corresponding mean difference was −0.00386. Restoration uses oracle knowledge of the missed pair and estimates a conditional effect on eligible pools. The contrast between learners also spans different replay pools, evaluation banks and reward features; it cannot identify the optimizer as the sole explanation. [Per-arm planning results](results/doorkey_bottleneck_planning/per_arm.csv) · [Per-pool PPO results](results/doorkey_bottleneck/pool_results.csv)

## 6. From missing comparisons to expected return loss

Let ρ be the probability of purchasing at least one strict preference. Let J★ be the mean native return for earliest completion and J₀ the return for uniformly random commands. For the specified planner, exactly fitted to the native teacher, the following identity holds.

```text
Expected return under A − expected return under B = (J★ − J₀)(ρₐ − ρᵦ).
```

**Proof.** A tied pair has identical terminal feature vectors, so its likelihood contributes a constant. An all-tie batch has the unique regularized minimizer w = 0. For a strict comparison orient the feature difference d as winner minus loser. Both entries of d are nonnegative and at least one is positive. At the minimizer of the pairwise logistic loss with a unit quadratic penalty, w equals the sum of d / (1 + exp(w · d)) over strict pairs. Thus a batch containing a strict preference gives nonnegative weights with at least one positive entry. Every evaluation layout admits success before the horizon. Earliest success maximizes fitted utility, with ties among successful times resolved in its favor. Conditioning on the presence of a strict comparison proves the identity.

**Bound on recorded pools.** Given fixed episode ranks, write W for the sum of inverse ranks of successes and hₜ for the sum of the first t reciprocal integers. Until the first success is drawn, its class retains total weight W. After t draws the remaining total is between h₁₀₂₄ − hₜ and h₁₀₂₄. These two denominators bound the conditional probability of selecting a success at each draw. If the pool has j successes and one is selected, it has at least (256 − j)/255 probability of being paired with a timeout for 1 ≤ j < 256. Applying these inequalities with unfavorable tie ranks for A and favorable ones for B bounds the difference without Monte Carlo sampling. For example, pool 700 contained a single success. A selected it with probability at least 0.8664 and B with probability at most 0.1120. Any partner for this success yields a strict preference.

Across the twelve recorded pools the equal-weight lower bound on ρₐ − ρᵦ is 0.569620. Backward evaluation over all native actions and reachable physical states on the 100 held-out layouts gives J★ = 0.9691 and J₀ ≈ 0.01536. The expected return loss is at least **0.5432**. This retrospective bound averages over fresh query draws and evaluation actions conditional on these particular replay pools. The empirical interval in Section 5 describes variation across independent pools using the observed matched draws.

**Existence before collection.** A separate construction uses a native layout with an 18-command route. The collectors attempt pickup at step 6 and unlocking at step 12 with independent probability 1/32 each. Skipping either interaction causes waiting until the 360-step timeout. Both collectors therefore succeed with probability 1/1,024. While stalled, A chooses two equivalent commands uniformly and B favors one with probability 0.999. A success scores approximately −0.385 per step. A's timeouts score at most −0.658. Under B, a timeout outranks a success unless it uses the less likely waiting command at least 20 times. A binomial tail bound and successive-sampling bounds give ρₐ ≥ 0.628378 and ρᵦ ≤ 0.215177. About 36.8% of entire pools have zero successes and contribute zero difference. Including them, native expected return loss exceeds **0.3936**. This construction tries each gate once and evaluates on its specified layout. The empirical collectors retry both gates. The full derivation includes the exceptional-event bounds, outward rounding and native uniform-policy calculation. [Detailed proofs and pool bounds](FULL_EPISODE_HARM_THEOREM.md)

## 7. Discussion and limitations

**What the preferences contribute.** The planning learner knows how to reach the goal. It must infer from labels whether the teacher values doing so. If it received the native objective directly, it would choose an earliest route under both arms. The experiment therefore isolates a cost of withholding informative labels from a learner with a strong reward prior. Scalar outcome supervision could convey the same information. Two timeouts tie because of the specified teacher; people who value intermediate progress could distinguish them.

**Dependence on the default.** An uninformed planner that already favors the native goal could hide the native return cost. We also evaluated equally weighted native and sign-reversed teachers using signed returns. A common uninformed policy's returns cancel across those teachers. A strict preference permits earliest success for the native teacher and timeout for the reversed one. The observed mean signed advantage was 0.3230 (95% interval 0.1715 to 0.4746). This diagnostic examines the default-policy explanation under an explicitly different teacher distribution.

**Conditions for transfer.** Harm requires both an acquisition disadvantage and a learner for which the missing evidence changes behavior. Its frequency under naturally occurring checkpoint drift remains uncertain. The stress test deliberately concentrates the waiting distribution and makes physically useful actions rare. It establishes neither a typical effect size for PPO nor a threshold success frequency. A direct extension would vary progress probability while holding acquisition, planner and budget fixed, retaining every pool and measuring strict-label coverage alongside return.

**Entropy and scoring.** Both positive cases match physical behavior and allow command entropy to differ. A pure permutation of within-effect command probabilities at each state admits a coupling under which every executed command has the same own-policy likelihood as its counterpart. If future decisions depend on physical state and time, this preserves the distribution of scores and teacher utilities. Establishing positive harm at matched average command entropy requires a different argument. Likewise, scoring short segments, querying iteratively or using a human teacher changes the quantity being tested.

## 8. Conclusion

In DoorKey, collectors that generated identical physical histories gave a likelihood-based sampler different access to successful episodes. For the planner, one missed comparison could determine whether the policy followed a shortest route or acted uniformly. The full-episode return loss survived averaging over the randomness of query selection. For PPO, the loss of revealing comparisons was clear and the downstream return comparison remained inconclusive. These outcomes identify both a failure mechanism and a practical boundary on claims about its consequences.

## Reproducibility materials

The run-all notebooks contain the collection, query, fitting and evaluation procedures. The saved summaries report all pools and the verification records check the archived outputs. The theorem checker reconstructs the original A/B queries and labels, enumerates native transitions, and computes the bounds with outward rounding. With the project dependencies installed, run `python colab/verify_full_episode_harm.py` from the project folder. [PPO notebook](H6_DoorKey_Bottleneck_Stress.ipynb) · [Planner notebook](H6_DoorKey_Planning_Control.ipynb) · [PPO summary](results/doorkey_bottleneck/summary.json) · [Planner summary](results/doorkey_bottleneck_planning/summary.json) · [PPO verification](results/doorkey_bottleneck/verification.json) · [Planner verification](results/doorkey_bottleneck_planning/verification.json) · [Theorem checker](colab/verify_full_episode_harm.py)
