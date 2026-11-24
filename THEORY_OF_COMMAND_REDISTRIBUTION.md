# Can equivalent commands drift, and how long can it take?

**H6 theory note · 22 November 2026.** The short answer is **one update, many updates, or never**. Equivalence constrains the simulator; it does not specify the optimizer. Below are a no-drift theorem, an exact one-update criterion for a standard policy-gradient algorithm, and a time-to-threshold theorem for a model with shared parameters. The third result gives an example where the physical behavior at the state of interest remains exactly fixed throughout training.

These are derivations for stated models, not claims of new policy-gradient theory or timing estimates for neural PPO. For the research question about feedback, see the [problem statement](PROBLEM_STATEMENT_AND_RELATED_WORK.md); for the planned measurements see the [execution plan](EXECUTION_PLAN.md).

## 1. Define what moves, where, and by how much

Use a finite action space and a Markov policy. If time matters, include the clock in the state. Two commands are equivalent at state s if they have the same joint distribution of next state, native reward, and termination flags, and the teacher does not judge their names. For a fixed effect class C at s, let:

- **m** = total policy probability of C at s.
- **q(a)** = probability of command a *conditional on choosing an action in C*: q(a) = π(a given s) / m. Assume m > 0.
- **D(t)** = half the sum over a in C of the absolute differences between q at updates t and 0. This is total variation distance. For a two-command class with pickup share p, D(t) = |p(t) − p(0)|.
- **T(δ)** = the first update t for which D(t) ≥ δ; set it to infinity if there is none. A move from 50:50 to 60:40 has δ = 0.10, not 0.20.

This separates three things: any nonzero change, a *meaningful* change such as ten percentage points, and a harmful change in feedback allocation. None implies the next. The update index, number of visits and wall-clock time are different units.

## 2. Theorem 1 — the task does not identify or force the split

**Statement.** Suppose two policies assign the same total probability to each effect class at every state. They induce the same joint distribution of physical state trajectories, rewards and termination from the same initial distribution. They can nevertheless have different within-class command splits.

**Proof.** At a given state, the distribution of the next physical outcome is a mixture of the commands' outcome distributions. All commands within one class share one distribution, so their contribution is exactly that common distribution multiplied by the class's total probability. The within-class split does not appear. Summing over classes gives the same one-step law under both policies. Start from the same initial state distribution and apply this argument successively at every step. The full physical trajectory law, hence expected native return, is unchanged. The statement does not claim that the distribution of *recorded command names* is unchanged. ∎

**Corollary: no universal finite waiting time.** Construct a policy with a trainable distribution over classes and a fixed uniform split inside each class. Its behavior can improve while every within-class split stays fixed forever. Alternatively, an ordinary tabular softmax actor with equal logits for equivalent commands preserves their equality under exact, unregularized gradient ascent (proved next). Thus even an actively learning agent can have T(δ) = infinity for every δ > 0. No bound depending only on “these actions are equivalent” can be correct.

## 3. Theorem 2 — an exact one-update criterion for ordinary softmax policy gradient

**Setting.** Independent logits for each state and command; one simultaneous Euclidean gradient-ascent step of size η > 0 on expected undiscounted native return; exact gradients, no entropy bonus, momentum, clipping or parameter sharing. Let d(s) be expected visits to the state per episode, Q(s,a) its expected return after taking a, V(s) the current state value, and A = Q − V. Absorb any fixed objective normalization into η.

For equivalent commands i and j, define L = log(πᵢ / πⱼ), where both probabilities are evaluated at the **same state**. L also equals log(qᵢ / qⱼ) because the class mass cancels. Then one update gives

**L(new) − L(old) = η × d(s) × A(C) × (πᵢ − πⱼ).**

**Proof.** Equivalent commands have identical immediate outcomes and continuation law, hence the same Q and the same advantage A(C). The tabular softmax policy-gradient identity gives the gradient of return with respect to logit i as d(s) × πᵢ × (Qᵢ − V). This follows by summing the on-policy action gradient weighted by Q and using the softmax derivative: the derivative of πⱼ with respect to logit i is πⱼ × (indicator that i = j minus πᵢ). Finally, log odds equal the difference of the two logits. Subtract their gradient updates to get the displayed equality. ∎

**Consequences.** At a visited state, if the two probabilities are unequal and the common advantage is nonzero, their relative odds change in **one** update. A positive common advantage magnifies the initial imbalance; a negative one pulls the log odds toward equality for a sufficiently small step. Equal advantage does not mean equal *logit updates*, because the gradient is weighted by each command's current probability. If the logits start equal, the difference remains zero by induction. This deterministic result does not require sampling noise.

**Numerical check.** Make a one-step task with two equivalent commands earning 0 and another command earning 1. Let their probabilities be 0.30, 0.10 and 0.60. The common advantage is −0.60. With one visit and η = 0.1, the log odds decrease by 0.012. The first command's share of the redundant pair moves from 75% to about 74.77%. Drift is real, but small. The class mass can change too in this example; measuring the within-class ratio isolates the redistribution. The next construction holds the mass fixed exactly.

## 4. Theorem 3 — time to a specified drift with fixed physical behavior at the probe state

**Construction.** At each independent round the agent encounters one of two contexts:

| Context | Commands and native reward | What learns? |
|---|---|---|
| Empty square, the **probe** | With fixed probability m > 0, choose between pickup and toggle. Both spend one step and give the same outcome. All other effect probabilities are fixed. | The conditional probability of pickup in this pair is p. There is no local return advantage for changing p. |
| Key present, the **training context** | Choose pickup or toggle. Pickup earns 1; toggle earns 0. Episode ends. | Pickup probability is the **same** p, because the actor shares one parameter between contexts. |

Set p = sigmoid(θ) = 1 / (1 + exp(−θ)). At each round do exact gradient ascent on the expected reward **at the sampled context**, not a sampled-action PPO update. Let n count training-context visits. The probe gives zero gradient; the key context has expected reward p. Its derivative is p(1−p). Therefore

**θ(n+1) = θ(n) + η × p(n) × (1−p(n)).**

This learns from a legitimate reward signal where pickup matters. As a side effect of parameter sharing, the pickup share also changes where pickup and toggle are physically indistinguishable. The mass m of that pair at the probe never changes. This is a construction showing possibility, not a model fitted to DoorKey.

**Time bound.** Let p₀ be the initial share, choose a target p* with p₀ < p* < 1, and set B = logit(p*) − logit(p₀), where logit(p) = log(p / (1−p)). Let l and u be the minimum and maximum of p(1−p) on the closed interval from p₀ to p*. Let N be the first training-context visit count for which p ≥ p*. Then:

**ceil(B / (ηu)) ≤ N ≤ ceil(B / (ηl)).**

**Proof.** Before crossing the target, every update increases θ by at least ηl and at most ηu. It cannot cross before the maximum possible accumulated progress reaches B, and it must cross by the time even the minimum accumulated progress reaches B. Both bounds apply to the crossing update because its *starting* probability was still below the target. On this interval l > 0, so crossing takes finitely many training-context visits. ∎

**Worked example.** Start at p₀ = 0.50, target p* = 0.60 and use η = 0.10. Then B = log(1.5) ≈ 0.405465, l = 0.24, u = 0.25. Both ceiling bounds equal **17**. In this specified learning system it takes exactly 17 training-context updates to change the irrelevant split from 50:50 to at least 60:40. The first nonzero change occurs after just one such update.

**Corollary: visits versus elapsed rounds.** If the key context appears independently each round with probability ρ > 0, the waiting time for each key visit is geometric with mean 1/ρ. For the deterministic N above, the expected total number of rounds is N/ρ. For ρ = 0.20 the example gives **85 rounds on average**, not a guarantee by round 85. The exact probability of having crossed by round t is the probability that a Binomial(t, ρ) variable is at least N. Correlated visits in sequential DoorKey need not follow this law.

**What if training never visits the key context, or the actor has separate parameters in the two contexts?** In this construction, probe drift disappears. Also, choosing η or ρ arbitrarily small makes even finite drift arbitrarily slow. Together with Theorem 1 this rules out a task-independent prediction in steps, episodes or minutes.

## 5. How this connects to query selection — and where the proof stops

At fixed class mass, the raw log likelihood of a logged command changes by log(q_new / q_old). For a length-L episode, if only that single term changes, the mean episode score changes by log(q_new / q_old) / L. For example, when pickup rises from 0.50 to 0.60, a logged **toggle** falls from 0.50 to 0.40 within the pair. In a 36-step episode its contribution to the score change is log(0.40 / 0.50) / 36 ≈ −0.0062. An unaffected competing episode previously behind it by less than the magnitude of that change would overtake it. A larger original margin would prevent reversal. Other terms moving in opposite directions can cancel. The score based on physical-effect probabilities stays fixed by construction.

This proves a path from training to probability drift and, with a small enough score margin, to rank reversal. It does **not** prove that real policy checkpoints drift substantially, that important episodes lose rather than gain comparisons, or that the same 128 labels produce lower true return. Those are the empirical H6 questions.

## 6. Measuring time in our actual experiment

1. Keep the original early/late checkpoint contrast for the primary label-budget experiment. For a separate, zero-label timing diagnostic, save collector checkpoints more frequently (e.g. every 5,000 environment steps); log actual optimizer-update counts too. Pick a single fixed reference panel of replay states independently of observed drift; never compare different sets of states across times.
2. At each state enumerate all simulator-equivalent commands, read their policy probabilities under each checkpoint, and compute conditional shares and total variation from the reference checkpoint. Report both within-group drift and class mass: a large change inside an almost unused class may have little effect on replay ranking. Also report the fraction of logged episodes whose inclusion changes under coupled sampling.
3. Predeclare descriptive thresholds, e.g. 0.01, 0.05 and 0.10 TV, and state the denominator (per state/class or an explicitly weighted aggregate). Record first **observed** crossing per seed/group. With sparse checkpoints, excursions can occur and reverse unobserved; a non-crossing is only “not detected by the last checkpoint,” not “never happens.” Report the seeds with no detected crossing rather than averaging only fast ones.
4. Use the first profiled CPU run to translate environment steps into minutes. Do not substitute the 17 updates or 85 rounds above for measured PPO time. The real collector uses shared features, minibatches and a different update rule; a cached checkpoint calculation needs no new teacher labels.

**Sources for underlying results:** [Mei et al., On the Global Convergence Rates of Softmax Policy Gradient Methods](https://proceedings.mlr.press/v119/mei20b.html) and [Agarwal et al., On the Theory of Policy Gradient Methods](https://jmlr.org/papers/volume22/19-736/19-736.pdf) for softmax policy-gradient theory; [Baram et al., Action Redundancy in Reinforcement Learning](https://proceedings.mlr.press/v161/baram21a.html) for prior work on redundant actions. The example, its threshold and the H6 interpretation above are explicit calculations; the cited papers are not offered as measurements of DoorKey drift.
