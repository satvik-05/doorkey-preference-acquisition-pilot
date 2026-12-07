# Gripper-command scoring in simulated Panda Lift

The controller can receive different gripper magnitudes that lead to the same physical intervention. In this experiment, accounting for that equivalence changed which rollouts received queries. All three acquisition rules nevertheless found success-versus-failure evidence in more than 99% of query batches.

## Data and intervention

The public robomimic machine-generated Lift archive contained 225,000 control ticks in 1,500 trajectories, including 316 with positive native reward. In every trajectory the gripper magnitude ranged over more than 0.1 within at least one direction. This is variation over an episode, across states. The archive lacks per-action behavior log probabilities. We therefore used the successful demonstrations to fit a separate conditional tanh-Gaussian behavioral-cloning collector, then froze it and scored its own fresh actions.

From identical simulator starts, separately substitute +0.2 versus +0.9 and −0.2 versus −0.9 while holding the arm command fixed. In both checks, positions, velocities, actuator controls and solver warm-start acceleration matched at machine precision (maximum observed absolute difference zero), as did reward, termination and success through the changed step and eleven common continuation steps. These two checks support the sign-based formatter semantics at the tested state. They do not establish equivalence for a physical robot or every possible controller.

## Fixed-collector results

The development pool yielded 9/16 successful lifts. The four fresh evaluation pools yielded 21, 22, 20 and 20 successes out of 32, totaling 83/128. Together they contain 11,119 executed control ticks. All 128 full episodes had within-sign magnitude variation. Episodes ended at first lift or the 150-step horizon. A strict preference favors a successful lift over a failure; the teacher ties episodes with the same outcome.

| Selector | Mean strict comparisons out of eight | Batches with at least one strict comparison |
|---|---:|---:|
| Raw joint action density | 3.825 | 99.425% |
| Arm density and gripper-direction probability | 3.757 | 99.338% |
| Uniform episode sampling | 3.791 | 99.538% |

Changing from raw to direction scoring replaced 4.43% of the 16 selected episode IDs on average under matched acquisition keys. The raw-minus-direction difference in strict comparisons was +0.069 per eight labels, and its sign varied across pools. Query draws were repeated 2,000 times per pool. They characterize sampling variability conditional on four episode pools from one trained policy.

## Interpretation

This supplies a working simulation example in which command redundancy occurs during purposeful manipulation. The high frequency of both outcomes left little room for any sampler to improve the probability of obtaining at least one strict comparison. The results provide no evidence of downstream policy harm. This was a comparison of scoring rules on fixed on-policy data; it did not manipulate drift between two policies or train a reward model. A scarce-success setting or another collector would answer a different question.

See [the pool-level estimates](acquisition.csv), [protocol](PROTOCOL.md), [archive audit](archive_audit.json), [paired simulator checks](equivalence.json) and [reproduction instructions](README.md).
