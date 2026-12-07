# Matched-collector Lift experiment

This experiment extends V2's single-collector scoring screen. Both arms execute full episodes in robosuite Lift. V1 and the original V2 screen remain independently reproducible.

## What changes between arms

For a base draw with gripper command g, A sends g. B sends sign(g) times f(abs(g)). The increasing, continuous f has slope 1.75 below magnitude 0.5 and slope 0.25 above it. For instance, an A command of +0.8 becomes +0.95 in B. Both arms send the same six arm commands. Conditional on a fixed observation, the sign distribution is identical; the magnitudes within each sign have different distributions. This manipulation is deliberately designed and is independent of whether the episode will succeed.

At the realized B command, log density equals the corresponding A log density minus log f'. This follows by change of variables on each half of the action interval. With two proposals that only differ by a constant shift of every episode score, rankings could never change. Here each episode's score shift depends on the fraction of its gripper commands whose absolute value exceeds 0.5. The half-interval boundary has zero probability under the continuous base model. The sign-marginal score keeps the six arm density terms and the analytic Gaussian probability mass for the executed gripper sign; it is the same in both arms.

## Reproduce

Use the simulator and dataset setup from the parent README. Run `python run.py` followed by `python summarize.py` from this folder. Four CPU worker processes collect independent episode blocks. Seeding, development selection, pairing and all outcome definitions are in PROTOCOL.md. Existing complete CSV blocks are reused; use a new output directory for a new design.

Each evaluation CSV contains the reset seed, episode length, success, both own-policy scores, the shared sign-marginal score, and magnitude-change diagnostics. Simulator comparisons are assertions performed after every transition; a block cannot be written after a failed equality assertion. A seed-matched pair of rollouts counts as one physical episode in the analysis. Two thousand query batches per pool measure selection randomness conditional on a fixed replay.
