# Can equivalent commands lower the return learned from full-episode preferences?

**Yes, for a specified learner and a finite label budget.** On the twelve archived DoorKey planning pools, changing which native waiting command the collector favors costs the planner **at least 0.5432 in expected native return** when we average over fresh query draws and evaluation actions on the original 100 held-out layouts. A second construction gives a bound of **0.3936** even when the entire replay pool is generated afresh. Both bounds include batches containing nothing but ties. The first uses measured episode ranks. The second follows from an explicit on-policy rollout distribution.

The original empirical return difference on the planning pools was 0.6325. Its paired 95% interval was [0.3357, 0.9293]. That experiment used one matched query draw per pool. The bounds below are a retrospective mathematical analysis with a different target. The earlier checkpoint study and the primary bottleneck study with PPO both left systematic PPO harm unresolved. [Empirical results](DOORKEY_BOTTLENECK_RESULTS.md) · [Planning protocol](DOORKEY_PLANNING_CONTROL_PROTOCOL.md) · [Checkpoint study](ON_POLICY_DOORKEY_RESULTS.md)

## 1. What is being compared?

A and B are two collection policies. At a state where several commands do the same thing, each collector can divide its waiting probability among them differently. Equivalent commands give the same next physical state, elapsed time, reward and terminal flags. Both policies assign the same total probability to every physical effect. Coupling those effects makes each pair of full physical trajectories identical, even though each policy executes and scores its own sampled commands.

Each pool has N = 1,024 episodes. Each runs from reset until reaching the goal or the native H = 360 step limit. The selector ranks each episode by its mean per-step command log probability under its own collector. Rank 1 has the highest score. It draws m = 256 distinct episodes without replacement with weights 1/rank, then pairs them uniformly at random to buy 128 labels. The teacher prefers the larger whole-episode native return. A timeout earns zero. A success at step t earns 1 − 0.9t/H, so two successes at different times receive a strict preference.

The downstream planner knows the dynamics and two possible terminal reward features. It learns their coefficients from the queried preferences. Let F be the feature vector of an episode.

```text
F(timeout)       = (0, 0)
F(success at t)  = (1, 1 − t/H)
fitted reward    = w · F
```

The planner executes a maximizing plan, breaking a tie among equally rewarded successful completion times in favor of the earliest. If both coefficients are zero it uses uniformly random native commands. Let J★ be the mean native return from the shortest plan and J₀ the mean native return from this default, on the same evaluation layouts. Throughout, positive harm means the return under A exceeds the return under B.

## 2. Why preferences can affect return in this learner

**Lemma.** Let ρₓ be the probability that selector X buys at least one non-tied preference. For the native teacher and the specified exactly optimized planner,

```text
E[Jₓ]       = J₀ + (J★ − J₀) ρₓ
E[Jₐ − Jᵦ]  = (J★ − J₀)(ρₐ − ρᵦ).
```

**Proof.** A tied comparison has identical terminal feature vectors on its two sides. Its pairwise logistic loss is constant in w. With only ties the quadratic regularizer has the unique minimizer w = 0. For every strict comparison orient the feature difference dᵢ as winner minus loser. Each coordinate of dᵢ is nonnegative and at least one is positive. This holds both when a success beats a timeout and when a faster success beats a slower one. After dropping constant terms the strictly convex objective and its first-order condition are

```text
L(w) = ½‖w‖² + Σᵢ log(1 + exp(−w · dᵢ))
   w = Σᵢ dᵢ / (1 + exp(w · dᵢ))    at the minimizer.
```

If there is any strict comparison, both coefficients are nonnegative and at least one is positive. Every evaluation layout has a shortest completion before H. Its fitted reward is positive and maximal. The planner therefore executes the earliest completion. Conditioning on whether any strict comparison was bought proves the formulas. Evaluation uses the same layout distribution for both arms and fresh evaluation randomness independent of the queries. ∎

This explains precisely how much work the preferences do. They can distinguish two control policies even when the learner already knows how to reach the goal. The learner never receives a numerical training return. The simulated teacher derives its comparisons from that return. Giving the planner the true objective directly would make its return J★ in both arms. The result makes no claim that subjective human judgments or pairwise labels are uniquely necessary.

## 3. Bounds using the actual full episodes

Fix one of the recorded pools, including both streams of logged commands. Let j be its number of successful episodes, with 0 < j < m. Write hₜ = 1 + ½ + … + 1/t and h₀ = 0. Once the ranks are fixed, let W be the sum of the inverse ranks of all successes. Before a first success is selected, all this weight remains available. After t episodes have been selected the remaining total weight lies between hₙ − hₜ and hₙ, where n = N. The exponential-race sampler implements successive draws proportional to the remaining weights by the memorylessness of exponential random variables. Hence

```text
L(W) = 1 − (1 − W/hₙ)ᵐ
U(W) = 1 − ∏ over t = 0,…,m−1 of max(0, 1 − W/(hₙ − hₜ))

L(W) ≤ P(at least one success selected) ≤ U(W).
```

After selection, designate one selected success by its ID, independently of pairing. At most j − 1 of its m − 1 possible partners are other successes. Consequently

```text
ρₐ ≥ [(m − j)/(m − 1)] L(Wₐ)
ρᵦ ≤ U(Wᵦ).
```

The upper bound follows because a batch of only timeouts has only ties. For the lower bound, pairing the designated success with a timeout suffices. Other pairs can also carry information. If j = 0 both probabilities are zero.

For equal scores the implementation randomizes the order. The checker assigns each successful episode its worst possible tied rank in A and its best possible tied rank in B to bound the respective sums. It reproduces the original rounding of scores and all archived A/B query IDs and labels. It rounds the harmonic sums and weights outwards before using rational arithmetic for the bounds. Coupling the two arms' random draws is allowed because the difference in expected returns depends only on their marginal expectations.

| Replay pool | Successes out of 1,024 | Lower bound on ρₐ − ρᵦ |
|---|---:|---:|
| 700 | 1 | 0.754461 |
| 701 | 2 | 0.486186 |
| 702 | 8 | 0.354849 |
| 703 | 3 | 0.584111 |
| 704 | 2 | 0.781572 |
| 705 | 2 | 0.766060 |
| 706 | 4 | 0.606030 |
| 707 | 2 | 0.736345 |
| 708 | 2 | 0.170963 |
| 709 | 6 | 0.468539 |
| 710 | 6 | 0.460131 |
| 711 | 3 | 0.666193 |
| **Equal-pool mean** | **41 across 12 pools** | **0.569620** |

The 100 original held-out layouts share J★ = 0.9691 and J₀ ≈ 0.015357607 when layouts are weighted equally. The checker enumerates 7,056 reachable nonterminal physical states across those layouts and obtains each successor by stepping native MiniGrid. It verifies the shortest path length on every layout. Write f(s,a) for the physical successor and Vₜ(s) for the uniform policy's expected return just before command t. Its exact finite-horizon recursion is

```text
V at step H+1 is zero.
For each of the seven commands a, set s′ = f(s,a).
If s′ is the goal, its contribution is 1 − 0.9t/H.
Otherwise its contribution is V at step t+1 in state s′.
Vₜ(s) is the mean of the seven contributions.
```

This averages every possible uniform evaluation trajectory. The computation counts command strings with integers and divides once at the end.

**Consequence.** Substitution into the lemma gives **E[Jₐ − Jᵦ] ≥ 0.5432** on the twelve fixed pools with equal weight. This positive gap survives averaging over all possible query batches from the specified sampler, including its tie-breaking and pairing. The result is conditional on the recorded pools and the held-out layout bank. The fitted objective in the theorem is optimized exactly. The separately reported empirical returns came from the implementation's numerical optimizer.

## 4. A positive bound before any replay episodes are collected

**Theorem.** There exist two on-policy collectors in native DoorKey 6×6 with identical physical trajectory distributions for which switching from A to B costs the same planner **more than 0.3936 in expected native return** at 128 whole-episode preference labels. The expectation includes generating all 1,024 episodes, drawing the queries and executing the learned policy.

**Construction.** Collect and evaluate on native layout seed 10295. A shortest route takes 18 commands, picking up the key at step 6, unlocking the door at step 12 and entering the goal at step 18. Both collectors follow this route. At each of the two scheduled interactions they independently attempt the progress command with probability p = 1/32. If either attempt is skipped, they stay facing that object until the 360-step timeout. At such a state, attempting to walk forward is blocked. Both `forward` and `done` leave it unchanged apart from the advancing clock. A chooses between these waiting commands with probabilities (½, ½). B uses (0.999, 0.001) in favor of `done`. Each policy samples these commands itself. The simulator provides the native dynamics, termination and reward. The teacher compares native returns.

These are deliberately specified time-dependent policies. Unlike the archived collectors, they try each progress action only at its scheduled time. This separate construction makes a claim about fresh replay generation tractable. Both gates must be passed. The success probability per episode is q = p² = 1/1,024. The success count G is binomial with mean one. The probability of an entirely unsuccessful pool is about 36.77%, and those pools are included.

**Step 1. Bound the likelihood rank of a success.** Every success scores 2 log(p)/18 ≈ −0.38508. Each A timeout spends at least 342 steps waiting, so its mean log probability is at most −342 log(2)/360 ≈ −0.65849. Therefore every A success outranks every A timeout.

With B, let k be the number of times a timeout executes the less likely waiting command. Its total log probability is at least log(p) + log(1−p) + 360 log(0.999) − k log(999). With k ≤ 19 the mean is at least −0.37524, which outranks every success. The probability that any episode in the pool has at least 20 such waits is at most

```text
ε = 1,024 × choose(360, 20) × 0.001²⁰ < 10⁻²².
```

This is a union bound over episodes and sets of 20 steps. Conditional on a physical failure path, its waiting commands are independent and it has at most 360 opportunities. The score separations also survive the sampler's rounding to 12 decimals.

**Step 2. Bound the probability of getting a revealing preference.** When G ≥ 1, the rank-1 A episode is a success. Its selection probability is at least α = 1 − (7/8)²⁵⁶, since the initial weight sum is below 8 and its weight remains 1 until it is selected. The chance that its eventual partner is another success is at most (G−1)/(m−1), capped at one. Charging even E[G]/(m−1) for this loss gives

```text
ρₐ ≥ [1 − (1−q)ᴺ] α − 1/255 ≥ 0.628378.
```

For B, if G ≤ 64 and no exceptional timeout occurs, all successes have rank at least 961. Their total weight is at most G/961. Even on the last draw the remaining total weight is at least h₁₀₂₄ − h₂₅₅ > 4/3. The probability of selecting any success is therefore at most 256 × 3G/(4 × 961), by summing over the draws. Markov's inequality gives P(G ≥ 65) ≤ E[G]/65 = 1/65. Accounting for both exceptional events yields

```text
ρᵦ ≤ 1/65 + 256 × 3/(4 × 961) + ε ≤ 0.215177
ρₐ − ρᵦ ≥ 0.413202    using the unrounded bounds.
```

**Step 3. Convert the probability gap into return.** J★ = 1 − 0.9 × 18/360 = 0.955. On this layout the exact uniform-policy calculation gives J₀ ≤ 0.002223325. Thus **E[Jₐ − Jᵦ] ≥ 0.393689** using unrounded rational values. Even without computing J₀ numerically, the gap is strictly positive. A first-step `done` under the uniform policy has probability 1/7 and delays the earliest possible finish. ∎

## 5. What limits the claim?

- **Task knowledge.** The planner knows the dynamics and the two terminal features. One strict label is enough to change its behavior. A neural reward model and PPO need not respond this way. In the primary 16-pool PPO study the observed mean A − B was 0.0255, with a paired 95% interval of [−0.0255, 0.0765].
- **The reward prior.** If an uninformed planner already chooses the optimal route, J₀ = J★ and the lemma gives zero native harm. There is also a check independent of the common default. Give the native and sign-reversed teachers equal probability and evaluate signed return. With only ties the common default's two signed returns cancel. With a strict label the planner reaches the goal for the native teacher and times out for the reversed teacher. The expected signed gap is then ½ J★(ρₐ − ρᵦ), at least 0.2760 on the archived pools. The original experimental estimate for that diagnostic was 0.3230.
- **Command entropy.** The positive cases change how concentrated the probabilities over equivalent commands are. There is a specific on-policy case where systematic harm vanishes. If the policies have the same effect probabilities and merely permute the command probabilities inside each effect class at every physical state and time, couple each sampled command with its permuted counterpart. Its physical successor and its own-policy log probability agree at every step. Thus the joint law of physical histories and likelihood scores agrees, and so does expected return for this selector and learner. This argument assumes that future behavior depends on the physical state and time, without additional memory of command identities. Rescoring old commands held fixed is a different experiment. The existence theorem leaves the stronger positive claim at matched mean command entropy open.
- **Generality.** Rare goal episodes and an imposed waiting policy expose the mechanism. The twelve-pool bound concerns the recorded collectors and layouts. The fresh-pool theorem concerns its explicit construction. The prevalence of harmful drift in ordinary trained policies, its effect with human preferences and its effect under the published end-to-end PoLiCER pipeline remain open.

## Publication assessment and verification

I would submit a short RL failure-modes paper with the controlled result, the bounds and the inconclusive PPO outcome all visible. The mathematical contribution is a link from the ranks of rare informative whole episodes to a lower bound on downstream return loss. The broad ideas that action redundancy matters and that some preference queries waste labels already have substantial prior work. Baram et al. studied redundant actions in entropy-driven RL. Hu et al. studied misalignment between queries and policy needs. PoLiCER uses segment likelihood and inverse-rank sampling in its online pipeline. Our whole-episode result isolates this acquisition rule under matched physical behavior. I found no identical result in those papers. This assessment gives no field-wide priority guarantee. A past RLC workshop on failure modes is an example of a relevant audience. [Action Redundancy in Reinforcement Learning](https://proceedings.mlr.press/v161/baram21a.html) · [Query-Policy Misalignment](https://proceedings.iclr.cc/paper_files/paper/2024/hash/c703e3320a0d0f1ed2e2b95964249c17-Abstract-Conference.html) · [PoLiCER, Section 4.1](https://proceedings.iclr.cc/paper_files/paper/2026/file/efe406d6d2674d176cdcd958ce605d17-Paper-Conference.pdf) · [RLC 2024 failure-modes workshop](https://sites.google.com/view/rlc2024-icbinb)

For archival review, the Reinforcement Learning Journal is a more ambitious venue to consider. Its criteria ask whether the evidence supports the claims and whether the contribution interests the RL community. The open editorial question is whether the controlled regime teaches readers enough about the likelihood rule to warrant a full article. [RLJ reviewer criteria](https://rlj.org/reviewers-guide)

The checker reads the original archives, reconstructs the sampler's saved queries, verifies the witness route and waiting commands, enumerates the native transitions, and prints the outward-rounded bounds. It requires the project's NumPy, Gymnasium and MiniGrid dependencies. From the project folder run `python colab/verify_full_episode_harm.py`. [Reproducible checker](colab/verify_full_episode_harm.py) · [Original planning implementation](colab/bottleneck_planning.py) · [Original returns](results/doorkey_bottleneck_planning/summary.json)
