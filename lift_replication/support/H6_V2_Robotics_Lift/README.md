# Version 2 · Panda Lift acquisition screen

The results and frozen checkpoint in this directory belong to a separate experiment from DoorKey Version 1. The simulator is robosuite 1.5.1 with MuJoCo 3.3.7. The public machine-generated demonstrations are a mixture of SAC collectors. Only the freshly collected episodes have the known densities of our single policy.

## Reproduce

1. Set up Python with robosuite 1.5.1, mujoco 3.3.7, PyTorch, h5py, NumPy, pandas and SciPy. Use the Panda robot and its supplied OSC controller. Headless simulation is sufficient. The original CPU run disabled Numba JIT and used one OpenBLAS thread. On Windows this robosuite version expects the MuJoCo DLL beside its binding_utils.py; the run used the DLL from the pinned MuJoCo wheel.
2. Save the [versioned public dataset](https://huggingface.co/datasets/robomimic/robomimic_datasets/resolve/74fa018461f479cd9fd15b924a16103012096203/v1.5/lift/mg/low_dim_sparse_v15.hdf5) as `lift_mg.hdf5`. The file digest is in `archive_audit.json`.
3. Run `python lift.py alias` for the controlled simulator checks. Run `python lift.py train` to recreate the dataset audit and fit the checkpoint. The collector is a newly trained behavioral-cloning policy, separate from the SAC collectors of the archive.
4. Run `python lift.py collect 7100 16` for development. For each of 7201, 7202, 7203 and 7204 run `python lift.py collect SEED 32`. Each pool has a separate seed controlling the environment and policy samples. The CSVs store the realized outcome, episode length, and both mean scores.
5. Run `python acquisition.py` to reproduce the summary from the four evaluation CSVs alone. The sampled preference is strict if exactly one episode in the pair reaches the lift criterion before the horizon. The main endpoint records whether at least one purchased pair is strict.

## What the scores mean

The policy samples seven independent Gaussian coordinates conditional on the same observation, then applies tanh. The raw score is the mean across time of the sum of all seven transformed log densities. The direction score keeps the six arm terms and replaces the gripper log density with the log Gaussian mass on the executed side of zero. The transformation preserves sign. The arm and gripper heads share features, but the sampling covariance is diagonal, so the sign integral is analytic. This grouping captures the controller's sign formatter; other sources of physical equivalence could exist.

Both scores are computed on the very actions sampled and executed by the frozen policy. We compare ranks within each scorer. Raw density and sign mass have different units, so subtracting their numeric levels would not measure physical harm. Random keys for ranking ties, selecting distinct IDs and forming pairs are matched across scorers.
