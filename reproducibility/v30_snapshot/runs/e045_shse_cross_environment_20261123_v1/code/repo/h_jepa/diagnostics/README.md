# Controlled AntMaze subgoal diagnosis (phase one)

These scripts run the existing `ant_l3` planner with fixed seed42 weights and
complete simulator/wrapper/RNG snapshots. They do not change the production
planner or train a model. Experiment data and the frozen restoration helper live
at `/home/wgh/wgj/hjepa_data/subgoal_stage1_20261023`.

Read that directory's `PROTOCOL.md` before interpreting the results. Tasks 0, 5,
9 were selected as diagnostic cases; 12 runs are repetitions of three tasks,
not 12 independent tasks. Default rendering is retained.

Use the existing environment, explicitly binding both CUDA and EGL:

```bash
export HJEPA_GPU=0  # or 3
source /home/wgh/wgj/hjepa_data/repro_stage1/env.sh
python /home/wgh/wgj/H-JEPA/h_jepa/diagnostics/subgoal_phase1.py --mode gate
python /home/wgh/wgj/H-JEPA/h_jepa/diagnostics/subgoal_phase1.py --rep 0
python /home/wgh/wgj/H-JEPA/h_jepa/diagnostics/subgoal_measure.py --mode measure --rep 0
python /home/wgh/wgj/H-JEPA/h_jepa/diagnostics/subgoal_measure.py --mode audit
python /home/wgh/wgj/H-JEPA/h_jepa/diagnostics/subgoal_measure.py --mode branches --tasks 0 9
python /home/wgh/wgj/H-JEPA/h_jepa/diagnostics/subgoal_report.py
```

Run repetitions 0 and 1 on each GPU. Assign branches for tasks 0/9 to GPU0 and
task5 to GPU3; each saved state's repeats and controls stay on the same GPU.
Outputs are atomic and completed tasks are skipped. To change the protocol or
code after a completed run, use a new output directory instead of mixing runs.

`subgoal_phase1.py` copies tensors already produced by planning, records full
state and RNG before every call, and checks initial restoration and GPU binding.
`subgoal_measure.py` evaluates latent errors after the original episodes finish.
It excludes substituted/skipped goals and flags task success and truncation.

Fixed L3 branches retain the 20-environment-step target. Feedback at step10
leaves one L2 transition; dense projection with the checkpoint's window_size=1
encodes its endpoint into L3 space without extending the deadline. This is a
diagnostic adaptation, not the original full-episode controller. The open-loop
branch decomposes the second macro step from the predicted L1 endpoint.

Reachability witnesses use bounded legal actions, save the actual endpoint,
restore the full initial state, and verify exact physical replay. Witness model
errors evaluate those physical actions through L1 and the appropriate upper
projections. They do not certify a corresponding L2 latent action sequence.

MSE values have no calibrated binary reachability threshold. The residual ratio
(actual goal MSE / initial goal MSE) measures progress, not physical impossibility.
For feedback L3 branches, the initial high-level prediction and final execution
follow different feedback paths; use the separately recorded hindsight L1
prediction of the actual action sequence for action-matched model error.
