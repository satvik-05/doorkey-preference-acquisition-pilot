# Equivalent waiting commands and preference feedback

Controlled DoorKey pilot with an existence proof in a deliberately rare-progress regime. Start with [the revised manuscript](MANUSCRIPT.md), [the follow-up results](FOLLOWUP_RESULTS_20261124.md) and [the mathematical argument](FULL_EPISODE_HARM_THEOREM.md). The DoorKey follow-up protocols were recorded locally. Their first external release occurred after the DoorKey experiments. The [Walker Walk protocol](SEGMENT_SCREEN_PROTOCOL.md) was pushed before generation of the [segment-screen outcomes](WALKER_SEGMENT_SCREEN.md).

The release includes the study protocols, numerical summaries, analysis scripts and main figure. Large raw DoorKey replay shards and trained policy checkpoints remain in the working archive. The fixed layout manifest is supplied under `inputs/`.

The [tie-break sensitivity](results/tie_break_sensitivity/summary.csv) reuses all 96 expanded-planner fits. Run `python colab/tie_break_sensitivity.py` to reproduce the four decision rules, paired pool intervals and 19-pool subset from the archived weights, returns and shortest path lengths in this release.

The [native-teacher fallback analysis](results/zero_fallback/summary.csv) holds all 48 native fits and their evaluation layouts fixed. Run `python colab/zero_fallback.py` to reproduce the five fallback estimates and the [paired acquisition comparisons](results/zero_fallback/acquisition_contrasts.csv). The fallback protocol was pushed before this retrospective rescoring. Both the pools and the earlier planner results were already known.
