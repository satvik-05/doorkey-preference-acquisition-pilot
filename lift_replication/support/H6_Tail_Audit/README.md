# Tail scoring audit

This exploratory reanalysis keeps each recorded success label and the common A/B physical path. It changes which part of each failed episode contributes to the acquisition score. The equal-duration diagnostic uses the same sampled length for first and last windows, and for both DoorKey arms. Successes retain their full scores. Thus window selection uses outcomes and is suitable for diagnosis only.

## Sampling and pairing

With a sample of k distinct episodes from an inverse-rank exponential race, exact.py integrates the probability that a clock rings before the cutoff. The other clocks that have rung at time t form independent Bernoulli variables conditional on t. A Poisson-binomial recurrence gives the single and joint inclusion probabilities. Numerical quadrature computes the expectations, averaging over random permutations of tied scores. Checks require the singles to sum to k and each row of joint probabilities to sum to (k-1) times its single inclusion probability, within absolute tolerance 1e-7.

For S selected successes, the expected number of mixed success/failure queries in a uniform random matching is S(k-S)/(k-1). Averaging requires the first and second factorial moments of S. The reported strict_pairs endpoint always means success versus failure, even if two successes finished at different times. These counts differ from the probability a batch contains at least one mixed query.

## Inputs and outputs

Run doorkey.py to read the private full-episode bottleneck planning shards (700 through 711 and 800 through 823) and reproduce doorkey.csv. There are 128 labels per 1,024 episodes. Each failed episode receives one success duration sampled with replacement from the same pool, with NumPy seed components 14402 and pool ID. Estimates are conditional on those durations. The script also checks Lift rank inclusion against 200,000 simulated races.

For Lift, recover_tail_traces.py in the paired Lift experiment reproduces 384 original episodes from recorded seeds and checkpoint. It checks each outcome, length and mean score before saving the per-step scores. Run lift_tail.py to compute lift.csv and lift_phases.csv. The duration sensitivity uses 128 assignments per pool, with common lengths for first and last windows. Acquisition and matching randomness are integrated out for each assignment. These assignments give sensitivity within the original three pools of one collector. The equally long first and last windows can overlap. The phase table gives both the length-at-least-50 sample and the length-at-least-100 sample with disjoint windows.
