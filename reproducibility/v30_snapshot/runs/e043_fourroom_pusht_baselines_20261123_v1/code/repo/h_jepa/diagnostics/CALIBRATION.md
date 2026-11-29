# L2→L1 feedback and candidate-ranking calibration

Experiment ID: `l2_feedback_calibration_20261025`.
Output: `/home/wgh/wgj/hjepa_data/l2_feedback_calibration_20261025`.

The world models (seed42/43/44) are frozen. This is a new local method experiment,
not a continuation of stage-three A/B/C/D labels. Production planner code is not
modified. GPU0/1/2 run task shards; all candidates and controls of one task stay
on the same physical GPU. CUDA and EGL device identities are verified.

## Frozen inputs and task split

`selection.json` uses seed 20261025: 30 training, 10 validation, 10 internal-test
task IDs. Checkpoints, states, and repeats of a task remain in one split. Exact
starting qpos/qvel plus goal-xy identities must be unique. This only checks exact
task duplicates, not generalization across maze layouts: all use the same maze.
The tasks have appeared in previous diagnostics, so this is internal holdout.

Two states per task/checkpoint are sampled from the two chronological halves of
eligible states. Eligibility requires a generated L2 goal, a two-block L1 horizon,
10 remaining recorded steps, and no prior task termination. Selection does not
consult future MSE, eventual success, or intervention outcomes. Input trace,
checkpoint and snapshot hashes are saved. The total is 300 states (240 development,
60 internal test). Test labels are not collected until `FREEZE.json` exists.

## Common prefix and information boundary

The fixed target is the original generated L2 goal, deadline 10 environment steps.
L1 `action_block=5`: a 5-step endpoint is one model action block, not five predictor
calls. The initial solve uses 100 candidates, 30 fixed AdamW iterations, existing
learning rate/prior/bounds, no early stopping. Its selected two-block action plan
is shared by A-prime/B/C/D. L2 endpoint MSE is the candidate selection cost.

The predicted L1 representation after the first block is saved before any physical
execution. B receives only this representation, fixed L2 goal, scalar projection
flags, and a constant dummy pixel tensor used by rollout for temporal shape. C
receives the actual observation's L1 encoding instead. No true history, proprio,
pixels, or state-dependent cache enters B's planning function. The projection at
remaining horizon one is dense, justified by every model's window size one.

The encoded true midpoint and candidate bank are saved before labels. All paired
selectors share these exact values. Renderer restarts can change pixels slightly
at identical physics; they must not regenerate candidate banks during resume.
Exact physical replay is required. Pilot encoding-label tolerance is
max(1e-5 absolute MSE, 0.1% of original MSE), and observed repeat error is saved.
The stricter initial bitwise-label assumption failed during engineering; those
attempts are archived separately and are not counted as formal samples.

## Candidates and model learning

At the real midpoint, run two independent 100-candidate optimizations, 30 iterations
each. First initialization is centered on the original remaining action, second
uses the standard prior. Retain four distinct lowest-model-cost final candidates
from each, then four Gaussian perturbations (std .15 in normalized action units)
of the first search's best. Exact duplicates are rejected. The original first
search winner is retained. No calibrator influences generation or optimization.

Each of the 12 candidates is physically executed for the remaining five steps
from the same complete midpoint snapshot. Save raw/normalized/clipped/sent actions,
physical transitions, rendered observations, actual L2 endpoint, original-input and
clipped-input predictions. Clipping is measurement only; execution policy is not
changed. Offline prediction/label calls are excluded from online compute ledgers.

Features: current L1 representation, fixed L2 target, projected predicted endpoint,
endpoint-minus-target, model MSE, action mean/std/max/temporal variation and bound
excess mean/max/fraction. Labels are actual endpoint MSE minus model MSE. The model
never sees realized execution features as inputs.

Each checkpoint has its own linear and MLP models. Training-only feature/label
normalization; Huber residual regression; AdamW lr .003; maximum 300 full-batch
epochs, validation Huber checked every five epochs, patience 50 epochs. Linear
weight decay {1e-4,.01,1}; MLP width {16,32}, decay {.001,.1}. Initialization seed
20261025 + checkpoint seed. Validation chooses lambda in {0,.25,.5,1} and model by
task-weighted selected actual MSE. Ties prefer lambda zero and smaller models.
Family winners and overall selected calibrator are frozen and hashed. D uses the
overall validation-selected calibrator; it is not necessarily an MLP.

## Controls and registered compute

- A: spend the total allowed planning compute at the original state, execute ten steps.
- A-prime: shared initial plan, continue the original last five actions; no replanning.
- B_mechanism: use saved predicted midpoint, 30 iterations per restart. Charge the
  same midpoint encoding work as C but deny B its output, for information isolation.
- C: true midpoint, 30 iterations per restart, minimum model cost among 12 candidates.
- D_same_candidates: exact C candidate actions and labels, replace selection only.
- B_budget: predicted midpoint, no encoding charge, spend remaining budget on search.
- D_budget: true midpoint, deduct calibration overhead before allocating search.

The budget cap is initial encoding + initial 30-iteration solve + midpoint encoding
+ two 30-iteration one-block searches + final 12-candidate scoring. Three training
pilots must agree on operation counts. A and budget arms choose the largest integer
iteration count within the cap. Unspent remainder is reported, never padded.

`torch.utils.flop_counter.FlopCounterMode` records registered dense/attention
forward AND action-backward FLOPs and operator counts; each actual search is metered.
One- and two-block per-iteration profiles are measured separately. Encoding,
projection, final candidate scoring and calibrator inference are included. This
is NOT an all-instruction hardware FLOP count: pointwise ops, sorting, transfers,
simulator/rendering and scalar optimizer work are outside registered FLOPs. CUDA-
synchronized elapsed operation times and whole-state elapsed time are saved. All
claims must say equal registered model compute budget, not exact equal wall time.
World-model training and data collection are separate offline costs.

Pure sorting evidence is the fixed-candidate table (random expected selection,
model ranking, linear calibration, MLP calibration). It uses identical labels;
the actual best candidate is only an offline oracle. D_budget-C is net method
benefit, not a pure sorting intervention when iteration counts differ.

## Outcomes and statistical gate

Primary local measure: fixed-deadline actual L2 target MSE; fixed-bank selection
regret to the best executed member. Supplemental: midpoint state-prediction MSE,
actual/start residual, no-progress, termination incidence, bound excess, compute.
Keep the simulator continuous through a terminal event with autoreset disabled to
measure the fixed endpoint; flag all such rows. All-row results are primary for
this local continuation estimand; pairwise nonterminal results are sensitivity
only and do not replace terminal-aware full-task evaluation.

Aggregate states within checkpoint/task, then fixed checkpoints within task. Use
10,000 task-ID bootstrap resamples (seed 20261025), not candidate-level inference.
Report checkpoint-specific effects, raw counts and intervals. Existing 10 test
tasks can leave wide uncertainty; nonsignificance is not proof of no benefit.

Before test collection freeze delta=max(5% validation C task-weighted mean MSE,
2*maximum pilot repeat label error). This is a declared engineering effect size,
not a physical success threshold. Eligibility for a separate full-task development
pilot requires D_budget-C mean <= -delta, upper paired 95% CI < 0, positive mean
same-bank improvement, and favorable D_budget-C direction in at least two of three
checkpoints. A failure is reported as uncertainty or absence of practical benefit
as warranted by intervals. Feedback-only evidence remains valid independently.

## Background lifecycle

`calibration_supervise.py`: verified pilots -> collect development -> fit models ->
freeze -> collect internal test -> evaluate local arms -> fixed-bank reports ->
task-bootstrap report -> stop. It does NOT start full-task episodes, expand sample
size, tune against test outcomes, send external messages, or invoke any model API.
Failures set `STATUS.json` to `needs_attention`; completed state files are retained.
Per-GPU locks and a supervisor lock prevent concurrent duplicates. Source hashes
are checked on launch and completion. Source edits require a new protocol/version.

Use `STATUS.json`, `worker_gpu*.json`, completion files and logs for progress.
Final local reports: `TEST_RESULTS.md/json`, `RANKING_seed{42,43,44}.json`.
The assistant should stop polling after verifying healthy background operation.
