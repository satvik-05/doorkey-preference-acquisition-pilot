# Likelihood-ranked preference queries under rare progress in DoorKey

**Narla Vishvesh, Jangala Satvik and G Vikas Reddy**

## Abstract

Likelihood-ranked preference acquisition can change when a policy redistributes probability among commands with identical physical effects. In a rare-progress DoorKey task, two on-policy collectors generated the same physical episodes. One dispersed waiting probability across equivalent commands at the key (A), while the other concentrated it on one command (B). Across 24 replay pools, at least one success-versus-timeout comparison reached the teacher in 23 pools under A, 13 under uniform acquisition and five under B. A known-dynamics planner took a shortest route whenever it received a strict preference. Its return therefore reflected coverage and its fallback when all labels tied. In this construction, prolonged waiting at the key leaves less time to finish, so command likelihood can act as a proxy for progress. The large return gap occurred only in the most extreme tested grid cell. The PPO result was inconclusive, and transfer to proficient, naturally learned collectors remains open.

## 1. Introduction

Consider a DoorKey agent facing a key. It can pick up the key, attempt to walk into it, or issue the native *done* command. Walking forward is blocked and *done* advances the clock. In this particular state those last two commands have the same effect. If an agent spends most of an episode waiting, a recording in which it repeatedly chose its most probable waiting command can have a high average command likelihood. An episode in which it actually picked up the key, unlocked the door and reached the goal can score lower. A teacher who sees outcomes would prefer the successful episode, provided it ever appears in a query.

This is a question about access to evidence. Realigning feedback with a current policy can be valuable when a replay buffer contains outdated behavior. Here we examine a different circumstance. Even when each episode comes from the very policy used to score it, a command probability measures both the probability of a physical effect and the probability of expressing that effect with a particular command. The second component can change which episodes reach the teacher.

The empirical question is whether a fixed label budget still covers successful episodes when only the probabilities of physically equivalent commands change. Uniform acquisition provides a reference because it ignores command likelihood. We first examined command probabilities from learned checkpoints, then isolated the mechanism in a task with deliberately rare progress. The known-dynamics planner makes the consequence of missing a revealing query transparent. PPO must also discover how to act under the fitted reward.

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

**Why A can favor success.** An episode stalled at the key spends many steps issuing waiting commands. Under A, each such command carries only a fraction of the waiting probability, which lowers the episode’s mean log likelihood. Under B, most waits use one highly probable command. The score averages over steps, so episode length alone does not determine rank. The fraction of the episode spent waiting at the key matters. The engineered link between waiting and failure offers a proxy explanation for A’s advantage. We did not independently vary that link or establish that likelihood measures a comparison’s learning value.

**Exploratory comparison with uniform acquisition.** The A-versus-uniform contrast was added after examining the original 12 planning pools. A, uniform and B bought 34, six and four success-versus-timeout comparisons across those pools. At least one strict preference reached 12, five and four pools, respectively. Mean held-out planner returns were 0.9691, 0.4148 and 0.3366. Effect-only scoring also selected few successes because rare physical progress itself has low likelihood. The paired contrasts appear below alongside the later-pool check.

**Repeat on the later pools.** Pools 800–823 were generated independently of the original twelve. Their A and B outcomes had already been examined. Before drawing the new uniform arm, we pushed the analysis rule to the private repository. We drew one uniform batch per pool using the original matched random keys, refitted the original two-feature planner for each arm, and ran the resulting policies on the same 100 held-out layouts. All A/B query IDs, native labels and layout-level returns matched the archive. Each pool contributed one paired difference. A minus uniform was the sole primary comparison on these pools. [Dated analysis plan](UNIFORM_REPLICATION_PROTOCOL.md)

| Pool set and contrast | Mean difference [95% interval] | Wins / losses / ties and exact p |
|---|---:|---|
| Original 12 · A minus uniform | 0.5543 [0.2434, 0.8652] | 7 / 0 / 5, p = 0.0156 |
| Original 12 · uniform minus B | 0.0782 [−0.0939, 0.2503] | 1 / 0 / 11, p = 1.0000 |
| Original 12 · A minus B | 0.6325 [0.3357, 0.9293] | 8 / 0 / 4, p = 0.0078 |
| Later 24 · A minus uniform (primary) | 0.3992 [0.1955, 0.6030] | 10 / 0 / 14, p = 0.0020 |
| Later 24 · uniform minus B | 0.3188 [0.1243, 0.5133] | 8 / 0 / 16, p = 0.0078 |
| Later 24 · A minus B | 0.7180 [0.5392, 0.8968] | 18 / 0 / 6, p = 0.00000763 |

The intervals are paired 95% Student intervals for the mean. The two-sided exact sign test asks whether a non-tied pool equally often favors either arm. For the primary comparison, all ten discordant pools favored A, meeting the prespecified criterion. Uniform also beat B in all eight discordant later pools, a secondary contrast with an unadjusted p value. The corresponding original contrast had only one discordant pool.

On the later draws, A, uniform and B respectively bought 77, 22 and six success-versus-timeout comparisons. These accounted for every strict label and reached 23, 13 and five pools. Coverage is the acquisition result. For this planner, a covered pool earns the shortest-route return and an uncovered pool earns its fallback return. The means of 0.9289, 0.5297 and 0.2109 are the same coverage result expressed in return units under the chosen fallback. They supply no independent evidence of a second learning effect. [Per-pool labels and returns](results/uniform_replication/per_arm.csv) · [Paired contrasts](results/uniform_replication/contrasts.csv)

**Downstream return.** A bought a revealing comparison in all 12 planning pools and B did so in four. The planners performed identically in those four. In the other eight B had only ties and used the uniform-command fallback. The A-versus-B planning comparison met its prespecified criterion. The primary PPO comparison missed its criterion. Both PPO policies had low held-out success rates (6.56% under A and 0.94% under B), and the median paired return difference was 0.00256.

![A and B rank the same physical episodes using different waiting-command probabilities. Each dot is the held-out native return under A minus the return under B on one original replay pool. Diamonds and bars give the paired mean and 95% Student interval. The panels use different vertical scales.](results/doorkey_bottleneck/paired_returns.png)

**Restoring one comparison.** In eligible pools we kept 127 of B's comparisons and replaced the remaining pair with an A success-versus-timeout pair. A sham intervention replaced the same slot with a fresh timeout-versus-timeout pair. Both retained 256 distinct episode IDs. Across eight eligible planning pools, restored and sham native returns averaged 0.96910 and 0.02037. Across 14 eligible PPO pools the corresponding mean difference was −0.00386. Restoration uses oracle knowledge of the missed pair and estimates a conditional effect on eligible pools. The contrast between learners also spans different replay pools, evaluation banks and reward features; it cannot identify the optimizer as the sole explanation. [Per-arm planning results](results/doorkey_bottleneck_planning/per_arm.csv) · [Per-pool PPO results](results/doorkey_bottleneck/pool_results.csv)

## 6. Expected return difference between A and B

Let ρ be the probability of purchasing at least one strict preference. Let J★ be the mean native return for earliest completion and J₀ the return for uniformly random commands. For the specified planner, exactly fitted to the native teacher, the following identity holds.

```text
Expected return under A − expected return under B = (J★ − J₀)(ρₐ − ρᵦ).
```

**Proof.** A tied pair has identical terminal feature vectors, so its likelihood contributes a constant. An all-tie batch has the unique regularized minimizer w = 0. For a strict comparison orient the feature difference d as winner minus loser. Both entries of d are nonnegative and at least one is positive. At the minimizer of the pairwise logistic loss with a unit quadratic penalty, w equals the sum of d / (1 + exp(w · d)) over strict pairs. Thus a batch containing a strict preference gives nonnegative weights with at least one positive entry. Every evaluation layout admits success before the horizon. Earliest success maximizes fitted utility, with ties among successful times resolved in its favor. Conditioning on the presence of a strict comparison proves the identity.

**Bound on recorded pools.** Given fixed episode ranks, write W for the sum of inverse ranks of successes and hₜ for the sum of the first t reciprocal integers. Until the first success is drawn, its class retains total weight W. After t draws the remaining total is between h₁₀₂₄ − hₜ and h₁₀₂₄. These two denominators bound the conditional probability of selecting a success at each draw. If the pool has j successes and one is selected, it has at least (256 − j)/255 probability of being paired with a timeout for 1 ≤ j < 256. Applying these inequalities with unfavorable tie ranks for A and favorable ones for B bounds the difference without Monte Carlo sampling. For example, pool 700 contained a single success. A selected it with probability at least 0.8664 and B with probability at most 0.1120. Any partner for this success yields a strict preference.

Across the twelve recorded pools the equal-weight lower bound on ρₐ − ρᵦ is 0.569620. Backward evaluation over all native actions and reachable physical states on the 100 held-out layouts gives J★ = 0.9691 and J₀ ≈ 0.01536. Under this fallback, the expected return advantage of A over B is at least **0.5432**. This retrospective bound averages over fresh query draws and evaluation actions conditional on these particular replay pools. The empirical interval in Section 5 describes variation across independent pools using the observed matched draws.

**Existence before collection.** A separate construction uses a native layout with an 18-command route. The collectors attempt pickup at step 6 and unlocking at step 12 with independent probability 1/32 each. Skipping either interaction causes waiting until the 360-step timeout. Both collectors therefore succeed with probability 1/1,024. While stalled, A chooses two equivalent commands uniformly and B favors one with probability 0.999. A success scores approximately −0.385 per step. A's timeouts score at most −0.658. Under B, a timeout outranks a success unless it uses the less likely waiting command at least 20 times. A binomial tail bound and successive-sampling bounds give ρₐ ≥ 0.628378 and ρᵦ ≤ 0.215177. About 36.8% of entire pools have zero successes and contribute zero difference. Including them, A's expected native return exceeds B's by more than **0.3936**. This construction tries each gate once and evaluates on its specified layout. The empirical collectors retry both gates. The full derivation includes the exceptional-event bounds, outward rounding and native uniform-policy calculation. [Detailed proofs and pool bounds](FULL_EPISODE_HARM_THEOREM.md)

## 7. Follow-up tests

**A teacher that distinguishes partial progress.** On 24 fresh pools, each arm retained the same 128 pairs under both teachers. The richer teacher ranks timeouts by highest achieved milestone (neither, key, unlocked). Both teachers rank any success above any timeout. The expanded planner in both conditions fits indicators for ever picking up the key, ever unlocking and reaching the goal, plus the success-time feature. It considers each attainable timeout stage as well as earliest and latest success. Equally valued plans follow the fixed priority neither, key, unlocked, earliest goal, latest goal; zero weights trigger the uniform default. The local analysis plan and its hash were recorded before relabeling. Their external release followed the DoorKey experiments.

B gained 185 strict comparisons, all distinguishing key pickup from no progress; A gained 1,204. Neither arm purchased a success-versus-unlocked-timeout query. In 19 pools none of B's 256 queried episodes reached the goal. Consequently the pairwise likelihood supplied no constraint on the goal coefficient, and the quadratic penalty set it to zero. Pickup received positive weight while unlocking, goal and completion time received zero. Four plan types tied for maximum fitted reward: key-only timeout, unlocked timeout, earliest success and latest success. The original order selected key-only on every evaluation layout in these pools, returning zero compared with 0.01142 for the matched uniform default. This small conditional loss depends on the order used to resolve ties.

Under the original order, the A-minus-B return gap was 0.7180 under native labels and 0.7268 under milestone labels, a paired change of +0.00883 [0.00581, 0.01184]. We then rescored all 96 archived fits on the same 100 layouts. This retrospective sensitivity analysis used rules pushed to the private repository before evaluating alternatives. We preserved the original uniform-action fallback for zero weights. Reverse uses the literal reverse of the original priority, so latest success precedes earliest success. Goal-first gives earliest success priority. Random chooses uniformly among maximizing plan types on each layout; its entries are exact expectations.

| Tie priority | Milestone A / B native return | Milestone gap [95% paired interval] |
|---|---:|---:|
| Original | 0.9287 / 0.2019 | 0.7268 [0.5458, 0.9078] |
| Reverse | 0.9329 / 0.2811 | 0.6518 [0.4895, 0.8142] |
| Random | 0.9399 / 0.4135 | 0.5264 [0.3953, 0.6575] |
| Goal-first | 0.9691 / 0.9691 | 0.0000 [0.0000, 0.0000] |

Across all 24 paired pools, the original, reverse and random priorities each gave 18 A wins and six ties (two-sided exact sign p = 0.00000763 for each). Goal-first tied all 24, leaving no discordant pair to test. Across the 19 affected B pools, goal completion was 0%, 100%, 50% and 100% under original, reverse, random and goal-first priorities. Corresponding native returns were 0, 0.1000, 0.2673 and 0.9691. Both arms always reached the goal under reverse priority; its residual return gap reflects the time penalty for finishing at step 360. Goal-first supplied an externally chosen preference for fast completion and erased the milestone gap. The milestone comparison diagnoses missing evidence about completion; the behavioral consequence depends on how the planner resolves indifference. [Protocol](TIE_BREAK_PROTOCOL.md) · [All arm estimates and paired intervals](results/tie_break_sensitivity/summary.csv) · [19-pool sensitivity](results/tie_break_sensitivity/subset.csv)

**Native teacher with alternative fallbacks.** The previous table varied the tie rule for nonzero fits. Under native labels the fitted weights were exactly zero in one A pool and 19 B pools. We rescored those fits on the same 100 layouts using five policies for a planner with zero weights. Every nonzero fit still chose earliest success. Uniform *acquisition* in Section 5 randomizes which episodes receive labels. Uniform *commands* here randomize what the planner does after fitting. Each interval below uses the 24 paired pools.

| Policy when all weights are zero | Native A / B return | A minus B [paired 95% interval] |
|---|---:|---:|
| Uniform commands (original) | 0.9289 / 0.2109 | 0.7180 [0.5392, 0.8968] |
| Always time out | 0.9287 / 0.2019 | 0.7268 [0.5458, 0.9078] |
| Latest success | 0.9329 / 0.2811 | 0.6518 [0.4895, 0.8142] |
| Uniform among five plan types | 0.9376 / 0.3712 | 0.5665 [0.4254, 0.7075] |
| Earliest success | 0.9691 / 0.9691 | 0.0000 [0.0000, 0.0000] |

For each of the first four fallbacks, 18 pools favored A and six tied (two-sided exact sign p = 0.00000763 for each). Earliest success tied all 24. With the earliest-success fallback both arms reached the goal by a shortest route on every layout, including pools with no strict native label. That choice supplies the correct objective when the labels are silent. The acquired evidence still differed. For a common fallback with fixed mean return F on this layout bank, the gap is (19 − 1)/24 times (0.9691 − F). The original uniform-command row uses the archived sampled returns for each pool. [Fallback protocol](ZERO_FALLBACK_PROTOCOL.md) · [All fallback estimates](results/zero_fallback/summary.csv)

**Native-reward PPO calibration.** Across 32 matched seeds, native-reward PPO averaged 0.19168 [0.12167, 0.26169] after 100,000 steps; ten seeds yielded zero. Arm A achieved approximately 15.3% of that native-return mean. This ratio describes attained return; PPO trained on direct native reward is a reference condition rather than a measure of how much information the preferences contain. Since native returns are nonnegative, the observed A mean of 0.02936 afforded little absolute room for B to do worse. The primary interval includes both signs. A future PPO comparison should first demonstrate useful reward-to-policy learning on development data and then lock the pipeline for an independent A/B test.

**Range of the effect.** Across twelve paired pools per grid cell, the original intervention gave a large mean loss only at 1/4,096 progress probability and 99.9% concentration. At that concentration the observed gaps were 0.795, 0.079, zero and zero as goal frequency rose from 0.43% to 4.98%, 40.27% and 97.36%. In each zero-gap cell, both arms bought a strict comparison on all twelve draws, which saturates this planner's return. Rates between tested points remain unresolved. A separate entropy-matched design changed the intervention to early versus late concentration. No cell showed a positive mean A-minus-B gap under that design. The grid cannot apportion the difference between entropy and the timing of randomness. [All cell estimates](results/entropy_grid/cells.csv)

**Continuous-control segment screen.** We tested the PoLiCER segment-scoring rule on frozen DMC Walker Walk rollouts from one low-cost stochastic controller. On 12 independent pools, the fraction of top-versus-bottom-quartile comparisons was 11.441% using physical commands and 11.480% after including a state-independent ignored command (paired change +0.039 percentage points, 95% interval −0.163 to +0.241). A height-conditioned nuisance gave 11.250%. No candidate among 4,800 reached the prespecified mean native reward threshold of 0.8. The result concerns relative return contrasts among low-performing 50-step segments from this collector. It leaves transfer to proficient SAC policies unresolved. The gate for an end-to-end run was not met. [Screen design and results](WALKER_SEGMENT_SCREEN.md)

## 8. Discussion and limitations

**What the preferences contribute.** The planning learner knows how to reach the goal. It must infer from labels whether the teacher values doing so. If it received the native objective directly, it would choose an earliest route under both arms. The experiment therefore isolates a cost of withholding informative labels from a learner with a strong reward prior. Scalar outcome supervision could convey the same information. Two timeouts tie because of the specified teacher; people who value intermediate progress could distinguish them.

**What a strict preference buys when the objective is unknown.** A planner that already knows to finish as early as possible achieves the highest native return even with no feedback. To separate that prior knowledge from information in a label, the original 12-pool planning study also evaluated two equally likely teachers on the same queries. One assigns an episode its native return, and the other assigns its negative. The planner knows the task dynamics and reward features. It learns which objective to pursue from the preference labels.

If all comparisons tie, the two teachers give identical evidence. A common fallback with native return F then earns F under the first teacher and −F under the second, for an average signed return of zero. This cancellation holds even for an earliest-success fallback. If a comparison reveals the direction of preference, the fitted planner can finish early for the native teacher and time out for the reversed teacher. On the 100 evaluation layouts this gives a mean signed return of (0.9691 + 0)/2 = 0.48455 for that pool. A revealed the preference in all 12 pools, B in four. The mean signed A-minus-B advantage was 0.3230 [0.1715, 0.4746], with eight A wins, four ties and a two-sided exact sign p of 0.0078. These two teachers were deliberately given equal weight. The diagnostic shows the value of identifying which objective applies under that assumption. It does not estimate how often a human teacher would prefer timeout. [Planning protocol](DOORKEY_PLANNING_CONTROL_PROTOCOL.md) · [Signed outcomes](results/doorkey_bottleneck_planning/per_arm.csv)

**Conditions for transfer.** Frequency under ordinary checkpoint drift remains uncertain. The large measured planner effect required an extreme combination of physical rarity and command concentration in the tested grid. One query draw per pool and fourfold spacing between progress probabilities limit resolution. The linear reward and 100k-step PPO pipeline also showed low return even in arm A.

**Entropy and scoring.** Both positive cases match physical behavior and allow command entropy to differ. A pure permutation of within-effect command probabilities at each state admits a coupling under which every executed command has the same own-policy likelihood as its counterpart. If future decisions depend on physical state and time, this preserves the distribution of scores and teacher utilities. Establishing positive harm at matched average command entropy requires a different argument. Likewise, scoring short segments, querying iteratively or using a human teacher changes the quantity being tested.

## 9. Conclusion

Likelihood ranking assigned different query priorities to the same physical behaviors when the collectors redistributed waiting probability among equivalent commands. With rare progress, strict-label coverage and mean planner return followed the order A, uniform, B in both pool sets. A’s advantage over uniform held in the prespecified later comparison. Uniform’s mean advantage over B was 0.078 on the original 12 pools and 0.319 on the later 24, where it was a secondary comparison with an unadjusted test. For the native teacher, the planner translated coverage into return according to its fallback. Defaulting to earliest success erased the gap. The checkpoint-derived test and PPO provide no clear evidence of systematic return loss under ordinary learning, and the Walker screen leaves transfer to proficient collectors open.

## Analysis status and timing

The unit of prespecification is the comparison. The same replay pools served different purposes. The early DoorKey protocols were recorded locally and first pushed after those experiments. Later protocol commits establish the order of the checks within the private project history.

| Analysis reported in this paper | Status | When the decision was made |
|---|---|---|
| V1 frozen-replay pilot and repeat fits | Exploratory | Used to develop the on-policy test. |
| Checkpoint-derived command changes on six paired pools | Prespecified | Layout split amended before collection. |
| Bottleneck PPO, A versus B | Prespecified primary | Before generating the 16 pools. |
| Uniform and effect-only controls, physical checks, label counts and restoration versus sham | Planned controls and diagnostics | Included in the PPO and planner protocols. The median success ranks summarize the observed draws. |
| Known-dynamics planner, A versus B | Prespecified within a secondary study | After early PPO results, before generating the 12 planner pools. |
| Equally weighted native and reversed teachers | Prespecified secondary diagnostic | Included in the 12-pool planner protocol. |
| Original planner contrasts against uniform | Post hoc A versus uniform. Uniform versus B was descriptive. | Uniform acquisition was a planned control. The A-versus-uniform claim followed review. |
| Planner identity, bounds on the recorded pools and separate analytical construction | Retrospective theory | The construction proves existence under its assumptions. |
| Native-reward PPO calibration on 32 seeds | Prespecified follow-up | Matched design fixed before new native-reward runs. |
| Milestone teacher, original versus later pools | Exploratory on 12 and prespecified on 24 | Endpoint and original planner priority fixed before relabeling. The 19-pool subset was identified afterward. |
| Alternative milestone priorities and native zero-weight fallbacks | Retrospective sensitivity checks | Each rule set was committed before rescoring known fits. |
| Progress and concentration grid, entropy weighting and permutation check | Prespecified follow-up and controls | Grid fixed before cell outcomes. Cell comparisons are descriptive. |
| Walker segment screen | Exploratory transfer test with prespecified gate | Protocol pushed before collecting screen outcomes. |
| Uniform acquisition on the later 24 pools | Prespecified reanalysis | A versus uniform was primary. Uniform versus B and A versus B were secondary. A and B outcomes were known before the uniform draw. |

## Reproducibility materials

The run-all notebooks contain the collection, query, fitting and evaluation procedures. The saved summaries report all pools and the verification records check the archived outputs. The theorem checker reconstructs the original A/B queries and labels, enumerates native transitions, and computes the bounds with outward rounding. With the project dependencies installed, run `python colab/verify_full_episode_harm.py` from the project folder. [PPO notebook](H6_DoorKey_Bottleneck_Stress.ipynb) · [Planner notebook](H6_DoorKey_Planning_Control.ipynb) · [PPO summary](results/doorkey_bottleneck/summary.json) · [Planner summary](results/doorkey_bottleneck_planning/summary.json) · [PPO verification](results/doorkey_bottleneck/verification.json) · [Planner verification](results/doorkey_bottleneck_planning/verification.json) · [Theorem checker](colab/verify_full_episode_harm.py)
