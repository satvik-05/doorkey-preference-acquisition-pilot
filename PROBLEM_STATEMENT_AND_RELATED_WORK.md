# When a useful recording looks unlikely for the wrong reason

**H6 · Problem statement and guide to related research · 20 November 2026**

> **Research question:** When a trained policy changes how it chooses between commands that have the same effect, does ranking past recordings by the likelihood of their individual commands divert preference labels away from consequential decisions and reduce the true return learned from a fixed feedback budget?

The easiest way to understand this project is to imagine that we have already paid for a robot to collect a thousand recordings. The decision now is which recordings a teacher should compare. A useful recording can contain both a trivial command and an important decision. We want to know whether a change in how the robot issues the trivial command can make the **whole recording** less likely to reach the teacher.

**Status:** This is a research question, not a finding about DoorKey or a published algorithm. An earlier synthetic sorting pilot motivated it. The pilot generated numeric records directly; it did not run MiniGrid or demonstrate naturally occurring drift. This guide explains the question and literature. The [execution plan](EXECUTION_PLAN.md) specifies the experiment, seeds, stopping rules and budget.

## 1. Follow one recording from the simulator to the teacher

In [MiniGrid DoorKey](https://minigrid.farama.org/environments/minigrid/DoorKeyEnv/), the agent needs to get a key, unlock a door and reach the goal. Suppose one recording shows the agent facing an empty square with empty hands. It sends **pickup**. It picks up nothing, stays in place and spends one step. Had it sent **toggle** at that moment, exactly the same thing would have happened. Later in the recording it reaches a locked door with the key and sends **toggle**. This time the command changes the door. Imagine the recording continues through arrival at the goal.

The first distinction is easy to miss: **the choice between pickup and toggle at the empty square is physically irrelevant. Spending a step there is not necessarily irrelevant.** Moving forward instead could save time. And toggle at the locked door is consequential. We never declare a command globally useless. We compare what two commands do in one particular state, including elapsed time, inventory, door state and whether the episode ends. These effects can be checked by restoring the same simulator state and trying both commands. [MiniGrid step implementation](https://github.com/Farama-Foundation/Minigrid/blob/master/minigrid/minigrid_env.py)

Now consider four jobs performed by different parts of the learning system:

1. **The collector** runs a policy and stores recordings. If it never encounters the door, there is nothing about unlocking for a selector to recover.
2. **The query selector** chooses two recordings to show the teacher. A *query* is this pair, not a single command. With 128 labels, we can ask 128 comparisons. H6 intervenes here.
3. **The teacher and reward learner** turn comparisons into a scoring rule. In the baseline the teacher is scripted: it prefers the episode with greater native task return and gives a tie for equal returns. The reward learner gets the outcomes shown in each recording and the preference, not the numeric task reward or the name of the ineffective command.
4. **The policy learner and evaluator** use that learned scoring rule to choose behavior, then check what happens on fresh layouts. For the CPU baseline, learning means choosing among a fixed library of controllers by their predicted return. Their actual task return is reserved for evaluation. This is a smaller claim than training a full RL agent from scratch on each learned reward.

There are two meanings of “preference” in ordinary speech here. “The **policy prefers pickup**” means it assigns pickup a higher probability. “The **teacher prefers episode A**” means the teacher judges A's outcome better. **The former changes in our intervention; the latter stays identical for any given pair.**

## 2. A worked example: same world, different feedback queue

Suppose the agent sometimes spends a step in place at an empty square. For this illustration, the combined probability allocated to pickup and toggle is 60%. All other commands, including any additional commands with this same effect, keep their individual probabilities fixed.

| At that empty square | Earlier command split | Later command split |
|---|---:|---:|
| Issue pickup | 50% | 10% |
| Issue toggle | 10% | 50% |
| Issue either of these commands | 60% | 60% |
| All remaining commands together | 40% | 40% |

**Recording A** is the complete episode above: it contains pickup at the empty square and later reaches the goal through the door. **Recording B** shows routine navigation. For easy arithmetic suppose the corresponding command in B has probability 30% in both policies, the episodes have the same length, and all other steps contribute equally to their individual-command scores. The selector asks: “How likely is the current policy to issue these exact recorded commands?”

Earlier, the distinguishing score contribution favors A: 50% versus 30%. Later, it favors B: 10% versus 30%. Taking logs and averaging over the equal-length episodes preserves this reversal. **Nobody edited A.** The unlock is still there, the teacher would still give the same judgment for A versus B, and no physical outcome has become less probable. Only the popularity of the recorded way of spending one step changed.

This does **not** mean that B is automatically queried instead of A. Rank-weighted sampling changes chances; it does not deterministically take the top episodes. Nor is A automatically informative against every partner. If A is paired with another equally fast success, the teacher may give a tie. Conversely, a contrast between two different routes can teach the agent something even if neither contains the particular door event we were watching.

One more detail matters in DoorKey: the native reward comes from reaching the goal, not merely touching the key or opening the door. An episode that opens the door but times out ties one that never found the key. We therefore count informative outcome contrasts and test what the model learns. We do not count every episode containing a key as a useful label.

## 3. What is obvious, and what is genuinely unanswered?

Three claims of increasing difficulty often get compressed into one:

| Claim | What would establish it? | Status |
|---|---|---|
| Individual-command likelihood can change while task behavior stays fixed. | A probability calculation like the example above. | Straightforward. Not our research contribution. |
| Such changes occur during ordinary policy training and alter which recorded decisions are selected. | Actual early/late checkpoints, unchanged replay, a controlled change only inside equivalent-command groups, and the resulting selected pairs. | Empirical. The toy pilot does not answer it for DoorKey. |
| Those changes consistently cost useful comparisons and hurt the resulting policy at the same label budget. | Worse learning of consequential choices and lower native return in matched experiments on fresh layouts. | **The principal open question in this project.** |

The last claim could easily be false. Ineffective commands might become rare before useful behavior appears. Their contribution might be too small to move whole-episode ranks. The remaining episodes might teach exactly the same choice. Or the shift might move labels *toward* better comparisons. Action equivalence alone predicts none of these outcomes. That is why we ask about the **direction and size of the learning effect**, not whether someone can manufacture a rank reversal.

## 4. The small amount of math needed to see the mechanism

For proofs that training can change the command split, cases where it never changes, and a worked time-to-threshold bound, see the [theory of command redistribution](THEORY_OF_COMMAND_REDISTRIBUTION.md).

Write **π(a given s)** for the probability the policy assigns to command *a* in state *s*. Place commands in the same group if they produce the same next-state, reward and termination distribution from that state, and the outcome-based teacher cannot distinguish their substitution. In deterministic DoorKey, exact cloned-state checks suffice. Seeing the same pixels, or getting the same immediate reward while ending up in different states, is insufficient.

For any recorded command, its probability factors into two terms:

**Probability of this command = probability of its effect group × probability of this command within that group.**

For example, if pickup and toggle are the only commands in an illustrative group of mass 0.60, and pickup accounts for one sixth of that mass, its probability is 0.10. If other commands produce the same effect in the real simulator, include them in the group as well. We do not hand-code a special pickup–toggle pair and ignore the rest.

- **Individual-command score:** average the log probabilities of the commands actually recorded, one term per step. This counts both factors.
- **Effect score:** at each step first add the probabilities of *all* commands in the recorded command's effect group; then take that log and average across the episode. Moving probability inside a group cannot change its sum. This score therefore cannot change under our intervention.
- **Uniform selection:** draw episodes without using either score. This tells us what the same feedback budget buys without a likelihood ranking.

Why not just compare an early and late policy? Because the late agent might also have learned to move forward more often or unlock doors more reliably. Then the two policies really do behave differently. Instead we use the **late probability of each physical effect in both conditions**. One scorer distributes that probability among equivalent commands in the proportions observed early; the other uses the proportions observed late. The first scorer is a deliberately constructed control, not a policy checkpoint that we claim occurred in training. No episodes are regenerated.

The swap in the table happens to preserve command entropy: it exchanges the names attached to two probabilities. Natural changes need not be exact swaps. Our primary constraint is **identical probabilities for physical outcomes**, not identical average entropy. Likewise, summing equivalent commands is a diagnostic based on simulator knowledge, not a claimed invention or a general solution for unknown robots.

## 5. What the closest papers actually answer

### PoLiCER: the selection rule we are testing

[PoLiCER, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/file/efe406d6d2674d176cdcd958ce605d17-Paper-Conference.pdf) asks how to spend feedback on behavior relevant to the current policy and how to reduce overfitting to early feedback. Its policy-likelihood sampling component ranks clips by how probable their recorded actions are under the current policy and gives better ranks more sampling weight. A separate critic-based component resets parts of training. The authors also compare aggregate actor entropy across sampling strategies on one task (Appendix D.1, Table 13). [Authors' sampling code](https://github.com/JongKook-Heo/PoLiCER/blob/main/reward_model/pls_reward_model.py)

**Our difference:** We ask when the scoring rule's proxy for relevant behavior breaks. A recording can become less likely *as a sequence of commands* while remaining just as likely *as a sequence of task effects*. An aggregate entropy comparison does not measure which consequential comparisons are lost for that reason. Our discrete DoorKey sampler applies the likelihood-ranking principle to complete episodes rather than segments; a negative result for it would not by itself invalidate the full PoLiCER system.

### Action Redundancy: the physical distinction is already known

[Baram, Tennenholtz and Mannor, UAI 2021](https://proceedings.mlr.press/v161/baram21a.html) explain why randomness over actions can misrepresent exploration. If many buttons lead to the same transition, trying different buttons need not take the agent anywhere new. The paper studies equivalent actions and ways of accounting for redundant action probability.

**Our difference:** Their concern is what behavior an agent **collects**. We hold all collected behavior fixed and ask what gets **labeled afterward**. We borrow the distinction between a command and its effect. We cannot claim to have discovered action redundancy, or that probability can be summed over equivalent commands.

### QPA: when feedback and the policy are misaligned

[Query-Policy Misalignment in Preference-Based RL, ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/c703e3320a0d0f1ed2e2b95964249c17-Abstract-Conference.html) studies how asking about the wrong parts of experience can waste feedback. It proposes near-on-policy querying and hybrid replay to better align the feedback with policy learning.

**Our difference:** QPA explains why it can be sensible to prefer recordings resembling current behavior. H6 tests a **false rejection** under that motivation: a recording looks outdated to an individual-command scorer even though the probability of the physical behavior has not changed across our two scoring conditions. “Queries can be misaligned” is already known.

### DUO: similar signal, different place in the pipeline

[DUO, AAAI 2025](https://ojs.aaai.org/index.php/AAAI/article/download/33824/35979) wants queries that are on-policy, uncertain and diverse. It uses policy likelihood to prioritize whole replay trajectories before forming segment candidates. It then filters candidates using uncertainty and diversity.

**Our difference:** DUO shows that another published pipeline uses the signal we question. It is not interchangeable with PoLiCER. A single unlikely command can matter in a short clip yet contribute little to a whole episode; a later filter can change the selected set again. Our experiment pairs whole episodes directly and does not apply DUO’s segment filters, so it cannot establish a DUO failure. Testing DUO would require measuring both admission to its candidate pool and survival through its filters.

### IMPEC: the closest prior experiment in broad outline

[Chen, Toyer and Shkurti, Exploring and Addressing Reward Confusion in Offline Preference Learning](https://arxiv.org/abs/2407.16025) build **Confusing MiniGrid**, with tasks designed to expose spurious correlations. Their IMPEC method chooses rollouts using information gain and uses preference transitivity to construct a ranking. They compare acquisition strategies under a comparison budget, then evaluate policies trained on the learned rewards. Results vary by task; even their door task is not uniformly solved by better acquisition.

**Our difference:** One cannot claim that studying *query selection, reward confusion and final return in MiniGrid* is new. What distinguishes H6 is the intervention: keep the candidate behaviors, teacher and probability of each physical effect fixed; vary only how likely the scorer considers the equivalent commands in those recordings. IMPEC asks which comparisons help resolve reward confusion. H6 asks whether a specific way of estimating current-policy relevance systematically causes the wrong comparisons to be bought.

### Tien et al.: the learner can learn the wrong lesson from the right data

[Tien et al., Causal Confusion and Reward Misidentification, ICLR 2023](https://openreview.net/pdf/f41368bc311fd0e894120cf88134acdbc361ec94.pdf) show that reward models can predict held-out comparisons well yet lead to policies with poor true return. Distracting features, noisy preferences and partial observability can worsen the problem. Appendix A.14 is important: they also investigated iterative acquisition using newly collected rollouts; low preference-test error did not ensure good task performance there either.

**Our difference:** Imagine that the teacher sees a successful unlock but the reward model learns “standing near doors is good.” That is the kind of downstream error their study warns about. If the teacher seldom sees the successful unlock because an ineffective command earlier in the episode lowers its rank, the failure **begins at selection**. Both can coexist. We therefore inspect which pairs were bought, hide the irrelevant command identity from the reward learner, and measure native return. Poor return alone cannot distinguish the explanations.

### ReCouPLe: explaining a preference versus choosing which preference to ask for

[Hwang et al., ReCouPLe, ICLR 2026](https://openreview.net/pdf/bee3581fd2d733a7a21f347ea821ebe3aa251802.pdf) give the reward learner a reason alongside a preference. If the teacher preferred a trajectory because of object size, that reason can help the model avoid learning an incidental color correlation. Their Meta-World dataset construction also exposes a relevant limitation: a pool of very poor trajectories gives few opportunities for reasons about near-goal behavior. They sample segments uniformly after constructing that pool (Appendix B.1).

**Our difference:** More informative labels, better candidate coverage and better selection are three different interventions. If the goal is never recorded, gathering better recordings addresses the problem. If a good recording is labeled but misunderstood, a rationale may help. If it was in the pool but an unlikely, equivalent command kept it out of the query batch, that is H6. ReCouPLe is relevant prior art, but adding language explanations to our first experiment would change the teacher and obscure the comparison.

## 6. Other papers we discussed, and why they matter

| Paper | Question it tackles | Boundary for our claim |
|---|---|---|
| [Information Directed Reward Learning (IDRL), NeurIPS 2021](https://papers.nips.cc/paper/2021/hash/1fa6269f58898f0e809575c9a48747ef-Abstract.html) | Which question tells us most about the return difference between policies that might be optimal? Learning a reward detail need not help choose a better policy. | The principle “buy feedback about decisions that matter” is established. Our question names a mechanism by which a particular practical sampler may violate it. |
| [A Generalized Acquisition Function for Preference-based Reward Learning, ICRA 2024](https://liralab.usc.edu/pdfs/publications/ellis2024generalized.pdf) | How should a query value distinctions between reward functions when some distinctions have little or no behavioral consequence? | Its equivalence concerns **reward hypotheses**. Ours concerns **commands in a given simulator state** and their likelihood in a stored recording. |
| [SENIOR](https://arxiv.org/abs/2506.14648) | How can state motion and direction help find behavior pairs that are easier to compare, alongside preference-guided exploration? | With the recorded states fixed, changing only the command probabilities does not change that state-motion criterion. A visually distracting movement would be a different intervention. |
| [CLARIFY](https://arxiv.org/abs/2506.00388) | How can preference-informed trajectory representations help avoid ambiguous comparisons between similar segments? | It addresses whether a teacher can distinguish the pair. A perfectly clear pair that is never shown is a different problem. |
| [Dong et al., Query Selection with Proper Latent-Representation Similarity](https://doi.org/10.1007/s10994-026-07197-6) | The publisher abstract frames query selection in terms of similarity between trajectory representations. | Related because it chooses pairs; pair similarity is distinct from changing the current probability assigned to equivalent recorded commands. Abstract-level comparison only, not full-text novelty clearance. |
| [Dynamics-Aware Rewards for Preference-Based RL](https://arxiv.org/abs/2402.17975) | Can a representation trained to capture environment dynamics improve how quickly preferences teach a **reward function**? | Using physical dynamics in preference learning is not new. We use exact simulator effects to audit **which data reach the reward learner**. |
| [R2N](https://arxiv.org/abs/2406.06495) | How can preference-based agents cope with irrelevant **observation features**? | In H6, the reward learner is not shown a new distracting observation. The nuisance is the relative probability of equivalent commands at selection time. |
| [RUNE](https://arxiv.org/abs/2205.12401) and [PAWS, ICML 2026](https://proceedings.mlr.press/v306/taranovic26a.html) | RUNE uses reward uncertainty to guide exploration. PAWS addresses a mismatch between segment-level preference supervision and step-level use of utility by working with segment advantages. | These constrained our older **H5** idea about what a comparison reveals about individual steps. H6 keeps the replay and episode boundaries fixed and studies which episodes receive labels. It does not claim to solve temporal credit assignment. |

Two further boundaries: [Skalse et al.](https://proceedings.mlr.press/v202/skalse23a.html) study what rewards can be identified from different sources of information, and [Ren et al.](https://arxiv.org/abs/1906.02845) show in a different field why likelihood can be dominated by background statistics. Neither reward ambiguity nor “likelihood can be misleading” is our discovery. [FLIP](https://doi.org/10.1109/IJCNN64981.2025.11228808) remains a relevant bibliographic lead on adaptive comparison methods; its full text was not verified in this review. The earlier [extended literature screen](../expanded_failure_mode_research_screen_2026-11-15.md) records additional work on other candidate projects; those papers are not all direct competitors to H6.

## 7. What would convince us, and what would change our minds?

We need a chain of evidence, not just a lower score:

1. **Occurrence.** In ordinary training on DoorKey, do early and late checkpoints actually redistribute probability among equivalent commands? Use real rollouts, not random tables or a hand-picked worst case. If there is little drift, the mechanism is unlikely to matter here.
2. **Allocation.** On the very same replay, does isolating that observed redistribution change the selected pairs? Do we lose outcome contrasts rather than just replace one redundant example with another? Count what was available in the pool before measuring what reached the teacher.
3. **Learning.** With the same 128-label budget, does the model become worse at ranking held-out consequential alternatives? Use matched situations, such as unlocking versus turning away, and check that a common continuation actually leads to different returns.
4. **Consequence.** Does the resulting policy earn less native reward on fresh layouts, across independent seeds? The main comparison is individual-command scoring **before versus after the isolated drift**. Effect scoring provides an invariance check; uniform sampling provides context. Uniform does not need to win for the proposed failure to be real.

Three outcomes would lead to different conclusions. If rankings shift but return is stable with a sufficiently precise estimate, the selector is sensitive but we have not found a practically harmful failure here. If nearly all episodes tie because the collector rarely succeeds, the test lacks supervision; it does not clear or condemn the selector. If the same pairs and labels yield different policies even after we synchronize downstream training, the experiment has a reproducibility or leakage problem. Fix that before interpreting a return gap.

## 8. What, precisely, is left open?

**Already answered:** Equivalent commands exist; raw likelihood can distinguish them; preference models can learn shortcuts; active query selection can influence return; and asking about behavior-relevant distinctions can use feedback more efficiently.

**What I did not find answered in the reviewed papers:** whether **naturally observed redistribution among equivalent commands**, isolated from changes in the probability of physical outcomes, **systematically costs a likelihood-based selector decision-relevant comparisons and true policy return at a fixed label budget**. A paper demonstrating or ruling out that chain under a substantively equivalent control would directly overlap, even if it used another name or simulator.

That is a bounded claim about the reviewed literature, not proof that no such paper exists. It is also a question with a useful negative answer: if a published-style selector changes which episodes it asks about but learns equally good behavior, the toy rank reversal was mathematically real and practically unimportant in this setting. Distinguishing those two possibilities is the project.
