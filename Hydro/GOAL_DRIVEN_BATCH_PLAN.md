# Goal-driven batch workflow

User direction: turn HydroPINN's verified batch work into an app workflow that
searches for useful predictive skill and produces reproducible paper evidence.
NSE and squared Pearson correlation R² targets are separately user-editable.
Both >=0.70 and both >=0.80 are practical/stretch presets, not fixed limits;
a user may request both >=0.90 or different thresholds for the two metrics.
No requested target is a promised outcome.

## Existing integration points

- `full_tuning_pipeline.cpp`: Qt process orchestration and source snapshot.
- `tuning_preset_actions.cpp`: Batch menu and sweep generation actions.
- `experiments/gistohq_sligo/generate_hyperparameter_sweep.py`: existing sweep
  generator; its legacy architectures/activations must not be passed blindly
  into the more restrictive causal forecast recipe.
- `batch/hydro_batch_runner.cpp`: production job execution/export.
- `experiments/gistohq_sligo/run_hydrofusion_radar_batch.py`: immutable inventory,
  resource watchdog, exclusive launch claim, native support and reload gates.
- `experiments/gistohq_sligo/hydrofusion_native_family_reproduction.cpp`:
  checkpoint reproduction and training-only transform verification.

This is the implementation contract, not a claim these controls already exist
in the GUI. The current 26-job rainfall comparison must finish unchanged.

## User workflow

1. Choose the verified data package, forecast origin/lead, allowed method
   families, separate editable minimum NSE and minimum R² thresholds, and finite
   resource limits. Offer0.70/0.80 presets without preventing a0.90 target.
   Display the metric definitions. Validate finite targets in[0,1]; warn that
   exact1.0 means perfect agreement/association rather than implying feasibility.
   Freeze the selected thresholds in the run plan. Changing thresholds creates
   a new plan revision without rerunning completed fits or resetting budgets.
2. Show data coverage, persistence skill, the common evaluation support and
   which periods have already been examined. Pin package/source/config/binary
   hashes and supported recipe options before launching anything.
3. Search a finite declared candidate inventory on training and validation
   folds only. Display completed/remaining jobs, resource use, best validation
   NSE/R², bias/tail diagnostics and a cancellation control.
4. Confirm the validation-selected candidate using declared seeds/folds, then
   perform the permitted terminal evaluation and fresh managed-bundle reload.
5. Export the selected model, CLI-rerunnable plan, provenance, metrics,
   persistence comparison, paired-seed table and saved plotting scripts/data.
   Produce a reviewable evidence package; never silently overwrite a manuscript.

## Selection and stopping

Keep a separate result for every family. The conceptual physical baseline is
a reference with a bounded training-only calibration option, not a neural model
that can necessarily achieve the same target. The app can identify the best
qualified method without claiming all five meet the goal.

Candidates must meet both metric thresholds on the declared validation
aggregation, outperform persistence under a prospective rule, and pass declared
bias/high-flow constraints. Aggregate scores must not conceal per-seed/fold
regressions. Use mean scores and a declared consistency rule, not a lucky best
seed or a selectively reported year. Exact consistency/bias/tail thresholds are
part of the frozen search plan, not chosen after seeing candidate results.

Stop on confirmed practical goal, confirmed stretch goal if selected in advance,
exhausted fit/time/artifact budget, exhausted inventory, predeclared validation
futility, user cancellation, or a verification failure. Report a reason code
and the best verified result even when the goal is unmet. No unlimited loop,
automatic retries, silent budget expansion or guaranteed-success message.

## Evaluation integrity

The search controller must not consume test metrics, test predictions or test
observations to rank, stop, prune or choose a family. A development-only engine
path is needed before claiming this isolation: the current fixed batch exports
test predictions for each run and is explicitly exploratory. Merely ignoring
a displayed test column is not a new blind evaluation protocol.

Repeatedly examined test periods remain development evidence. A final holdout
must be separately identified and authorized; this plan never permits access
to reserved observations x>=77016. If a fresh holdout is unavailable, label the
result exploratory instead of relabelling reused periods as unseen.

All candidate comparisons require matched native support and train-only
scalers/target scales. Changing rainfall products, history lengths or forecast
tasks must create a versioned comparison with explicit common support. Do not
improve scores by removing difficult events, changing area, shifting timestamps,
using unreleased rainfall or changing the metric definition.

## Implementation order and acceptance

1. Finish and independently analyze the active rainfall campaign. Do not launch
   extra research fits under its immutable plan.
2. Implement the controller/state/goal evaluator as a shared CLI backend with
   fabricated fixtures: finite plan validation, resume without repeated fits,
   cancellation, paired seed aggregation and explicit terminal reason codes.
3. Add a real development-only execution/evaluation path that does not expose
   test outcomes to the controller. Verify it through CLI and managed reload.
4. Add Batch > Goal-driven training to the Qt app using that same backend.
   Keep forecasts, support rules, transforms and metric calculations identical
   between CLI and GUI.
5. Test custom and unequal thresholds (including0.90), invalid/nonfinite/out-of-
   range targets, threshold revisions without duplicate fits or budget resets,
   target/budget/futility stops, partial failure, interrupted jobs,
   mismatched support, invalid metrics, corrupted checkpoint/scalers and attempts
   to use test scores. Include synthetic all-five smoke tests and unchanged
   legacy prediction checks before a new research search.
6. Freeze the next concrete candidate inventory and limits before actual fits.
   Existing broad user direction avoids routine repeated permission questions;
   it does not make the current campaign mutable or authorize reserved data.

Paper completion means a scientifically defensible, reproducible comparison
with limitations and verified figures. Reaching 0.70/0.80 would be useful;
failing to reach it honestly can still yield a complete research result.
