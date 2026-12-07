# Calibration handoff

Calibration uses immutable episode indices within each checkpoint. The runner atomically replaces each finished episode file. On restart it rebuilds counts from indexed files and replays missing trials with the original seeds. The progress JSON is a display snapshot and may lag a partially completed batch. Reuse the same workspace and launch command on restart.

Before evaluation, require calibration_archive/SHA256.json, recheck it with seal_calibration.py, and verify that decision.json reports three qualifying checkpoints. The sealer checks the complete ordered log against saved episode outcomes and selected checkpoint hashes. It also records the decision when fewer than three qualify. In that case report “Feasibility not met; acquisition hypothesis untested on fresh collectors.”

The only archived nonzero checkpoint with calibration and evaluation is 927 at update 100. For 814, update 25 produced 0/40 and 0/384; update 100 produced 5/40 during calibration only. Shared offline demonstrations have unavailable generation seeds.
