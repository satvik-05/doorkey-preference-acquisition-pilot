# H6 V2: A one-step counterexample for likelihood-based preference sampling

**Scope.** All three tasks in this report end after one command. Tasks 1 and 2 use hand-built replay pools. Task 3 samples episodes from a hand-specified policy in a separate one-step game. All three impose the command-probability shift. They share the acquisition rule with V1, and Tasks 2 and 3 share its label budget. They use none of the V1 DoorKey trajectories.

The construction gives an existence proof in a contextual bandit. A revealing comparison identifies the better action directly. In DoorKey, a preference compares two entire sequences, and many earlier and later actions can contribute to their return difference. **Harm on full multi-step episodes remains unestablished.** The completed experiment on 3,072 whole DoorKey episodes found that query membership changed and the original return loss did not reliably reproduce. [V1 full-episode results](H6_V1_DOORKEY_REPORT.md)

## Task 1. One hidden decision, three replay episodes, one label

**What the learner knows.** A one-step task has two physical choices, stay and try. Staying pays zero. Trying pays θ, where θ is equally likely to be +1 or −1 and is fixed for training and evaluation. Each physical choice has two interchangeable buttons with identical transitions and rewards. The learner knows the prior and the rules. Native rewards and the hidden world are withheld. The only information about θ comes from the queried preference. The fixed replay and both scorers are identical across worlds.

**What the teacher sees.** The replay holds one try episode and two stay episodes with distinct IDs. The teacher compares true returns, including ties. Try versus stay reveals θ exactly. Stay versus stay always ties. Evaluation lets the learner choose a physical action in the same world and measures its true reward.

| Logged command | Physical behavior | Probability under A | Probability under B |
|---|---|---:|---:|
| Try button 1, used by the try episode | Try | 0.45 | 0.05 |
| Try button 2, unused in the pool | Try | 0.05 | 0.45 |
| Stay button 1, used by the first stay episode | Stay | 0.25 | 0.25 |
| Stay button 2, used by the second stay episode | Stay | 0.25 | 0.25 |

Both scorers give each physical choice probability ½. Swapping the two try probabilities preserves full command entropy exactly. For a one-step episode, ranking by mean log probability is the same as ranking by command probability. The only informative episode moves from first under A to last under B. The order of the tied stay episodes has no bearing on informativeness.

**Proposition.** With one preference label, inverse-rank sampling without replacement, and a Bayes-optimal learner, the change from A to B reduces expected native return by **133/660 ≈ 0.2015**.

**Proof.** The rank weights are 1, ½ and ⅓, summing to 11/6. A query is informative exactly when it includes the try episode. Compute its inclusion probability by counting the two possible orders in which the sampler could miss it.

| Scorer | Probability of drawing both stay episodes | Probability of an informative query |
|---|---|---|
| A, try ranked first | (3/11)(1/4) + (2/11)(1/3) = 17/132 | 115/132 ≈ 0.8712 |
| B, try ranked last | (6/11)(3/5) + (3/11)(3/4) = 117/220 | 103/220 ≈ 0.4682 |

After an informative query, the learner tries in the +1 world and stays in the −1 world. Averaged over worlds, its return is ½. After a tie, the posterior remains evenly split and the best expected return is zero. Multiplying each inclusion probability by ½ gives **115/264 ≈ 0.4356** under A and **103/440 ≈ 0.2341** under B. Subtracting gives the stated loss. The expectation is over the hidden world and the query draw. An individual draw can give both learners the same information.

**Mechanism check.** Score episodes by physical-effect probability, as in arm C of V1. Every episode scores ½ under both scorers. With symmetric random tie-breaking, the try episode is included with probability ⅔ and expected return is ⅓ in both arms. Uniform sampling gives the same answer. If the recorded try episode instead used button 2, the raw-score advantage would reverse. The direction depends on which command carries evidence about the hidden decision in the frozen pool.

## Task 2. The same proof at the V1 budget

Freeze 1,024 one-step episodes consisting of one try and 1,023 stays. Use the same two worlds, command probabilities and teacher. Sample 256 distinct episodes by inverse rank and pair them into 128 queries. If the try episode enters the batch, its partner must be a stay, so exactly one label reveals θ. If it is omitted, all 128 labels tie. Repeating stay episodes is an intentional design choice that makes the value of every possible batch known.

Let p₁ and p₁₀₂₄ be the inclusion probabilities of the first- and last-ranked episodes in this weighted draw. Expected return is p₁/2 under A and p₁₀₂₄/2 under B. **The loss (p₁ − p₁₀₂₄)/2 is strictly positive.** To see why, give each ID an independent unit exponential draw E and select the 256 smallest values of E divided by its rank weight, as in V1. Hold all draws fixed and exchange the weights of the informative ID and the ID at the opposite end of the ranking. Moving the informative ID from last to first lowers its own sampling key and raises its competitor’s. Any draw that already included it still includes it. A positive-probability set of draws moves it across the selection cutoff. This proves strict improvement in its inclusion probability. Ties among stay IDs can be ordered identically by their independent tie-break keys in both arms, or the stay IDs can be relabeled without changing any label or return.

**Cheap reproduction.** Task 1 has only six ordered draws. Enumerate each, weight it by its sampling probability, and compare the totals with the fractions above. Task 2 needs only arrays of ranks and random numbers. Use matched draws, save the try-inclusion indicator for each arm, and report half the mean paired inclusion difference with its Monte Carlo standard error. Run the effect-score control and the button-reversal control alongside it. Neither task requires AWS, policy training or a learned reward model. Task 1’s six outcomes were checked by exact rational enumeration for this report. Task 2’s result above is analytic.

## Results from the first V2 run

For Task 1, exact enumeration reproduced the expected return of 115/264 under A and 103/440 under B. Each selected pair was labeled in both hidden worlds. The resulting loss was 133/660. Replacing the recorded try button with its equivalent partner exchanged those two returns.

For Task 2, we used 20,000 matched draws on one constructed pool, with random seed 20261123. Each draw used the V1 inverse-rank sampler for the scored arms, the same pairing randomness across arms, and 128 labels per arm. The table reports the fraction of draws that included the try episode and the resulting return averaged equally over the two hidden worlds.

| Scorer | Batches containing the try episode | Expected return estimated from draws |
|---|---:|---:|
| A · recorded command favored | 20,000 / 20,000 | 0.50000 |
| B · recorded command disfavored | 1,579 / 20,000 | 0.03948 |
| Physical-effect score · A and B identical | 4,962 / 20,000 | 0.12405 |
| Uniform | 4,903 / 20,000 | 0.12258 |

The estimated **A minus B return difference was +0.46053**, with paired Monte Carlo standard error **0.00095**. A included the informative episode in every observed draw. Its theoretical inclusion probability is below one. Reversing the recorded button exchanged the score arrays exactly, giving **−0.46053** with the same draws. Summing over equivalent commands made the arrays identical, giving an exact paired difference of **zero**. Both the physical-effect and uniform controls have theoretical expected return 0.125, since each selects 256 of 1,024 exchangeable IDs and an informative selection has expected value ½.

This is a deliberately extreme case. All information about the optimal action resides in one episode. Complete ordering by rank allows a change in command probability to move that episode past 1,023 otherwise uninformative stays. The simulation estimates the size of the effect for this pool. Independent query draws do not establish how common this configuration is in learned policies. [Run-all notebook](H6_V2_Constructed_Harm.ipynb) · [Implementation](colab/constructed_harm_v2.py) · [Numerical results](results/v2_constructed_harm/results.json) · [Matched inclusion indicators](results/v2_constructed_harm/matched_draws.npz)

## Task 3. Policy-generated rollouts with imposed command drift

We replaced the fixed inventory with **512 independently generated pools**. Each contained all 1,024 one-step episodes sampled from policy A. At reset, a decision state occurred with probability 1/256. In that state, stay paid zero and try paid the hidden world value (+1 or −1). In ordinary states every command paid zero. The collector chose try with probability ½. Of 524,288 sampled episodes, 2,054 reached the decision state and 1,004 tried there. We retained all 70 pools that contained no informative try episode.

**Drift check.** At the decision state, the two try buttons had identical rewards and transitions. Conditional on trying, A assigned the first button 90% probability and B assigned it 10%. The within-try total variation distance was 0.80. Raw command probabilities changed from (0.45, 0.05, 0.25, 0.25) to (0.05, 0.45, 0.25, 0.25). The physical-action probabilities and full command entropy remained equal. On the same rollout states and random numbers, A used button 1 on 897 of 1,004 tries, compared with 104 under a B probe. Every physical choice and reward agreed across the probe. Only A's original episodes entered the replay. B evaluated them as historical replay. We specified both policies by hand.

**Acquisition and evaluation.** Each arm bought 128 paired labels. A label revealed the hidden world if it compared a rare try with any zero-payoff episode. The learner saw only the preferences, knew the task family, and stayed when indifferent. Evaluation used 16,384 fresh resets per pool shared across arms and both worlds. Results average equally over the two worlds.

| Metric | A | B | Physical-effect scorer | Uniform |
|---|---:|---:|---:|---:|
| Revealing labels per 128 | 1.770 | 0.385 | 0.197 | 0.535 |
| Pools with any revealing label | 84.18% | 31.05% | 18.16% | 41.02% |
| Mean return at the rare decision | 0.42090 | 0.15527 | 0.09082 | 0.20508 |
| Mean return over all fresh episodes | 0.001622 | 0.000599 | 0.000352 | 0.000784 |

The paired loss in overall return from switching to B was **0.001023** (approximate 95% interval across pools 0.000931–0.001115). At the rare decision, it was **0.2656** (0.2422–0.2891). The physical-effect scorer is invariant to the button split, but it favored ordinary states here because their four equivalent commands had combined probability one. Invariance alone did not guarantee useful acquisition.

**One-label restoration.** A learned the hidden payoff and B missed it in 283 pools. The reverse happened in 11. In each of the 283, we retained 127 B queries and replaced one query with a comparison involving a revealing try identified from A. Replacing the same slot with a fresh zero-versus-zero comparison served as the control. The informative replacement raised rare-decision return from zero to 0.5 averaged over both worlds. The control left it at zero. This targeted diagnostic used knowledge of which comparisons reveal the world. Perfect recovery follows from the game's noiseless teacher and its single unknown payoff.

This run demonstrates that the loss survives stochastic rollout collection in a one-step simulator without prescribing which episodes enter each replay pool. Both the rare-decision structure and the direction of the command shift were engineered. [Run-all notebook](H6_V2_Rare_Decision_Rollouts.ipynb) · [Implementation](colab/rare_decision_rollouts_v2.py) · [Full results](results/v2_rare_decision_rollouts/results.json) · [Per-pool comparisons](results/v2_rare_decision_rollouts/per_pool.csv)

## What evidence would connect the construction back to ordinary RL?

The construction deliberately places unique information on a command that loses rank. V1 never showed that natural training produces this alignment. A follow-up could freeze new DoorKey states with the key in hand, branch each state into immediate unlock and immediate turn, and use the same continuation policy and matched randomness from the two successors. Repeated paired native returns would estimate the first action’s value under that continuation policy. An unlock that saves just one step should carry less weight than one that reliably averts timeout.

Before inspecting A/B results, fix the decision-value criterion and how selected queries will be mapped to those independently measured decisions. Verify that a 128-label reference batch has enough such comparisons to measure depletion. On fresh pools, test the sequence of predictions: B selects fewer high-value comparisons, equal-budget policies learn lower native return, and restoring the missing comparisons outperforms a matched random replacement at the same budget. Preserve null and reverse outcomes. That would test how often the constructed mechanism matters in practice. **V1 supplies a measured sensitivity. V2 supplies an existence proof. The frequency and practical size of harmful cases under natural policy training remain open.**
