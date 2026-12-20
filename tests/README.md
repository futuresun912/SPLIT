# SPLIT regression tests

Run `setup_SPLIT`, then `test_SPLIT` from the repository root in MATLAB or GNU Octave. No external data is required.

The solver checks cover both penalties, shared and task-specific designs, factor rescaling and recovery of a zero view block. Other checks cover selection, numeric types, held-out data and evaluation metrics.

The default suite also checks single and multiple starts, rank and dimension edge cases, checkpoint weights, stopping decisions, validation ties and inference with the selected model. `test_warm_proxy` compares the ridge results with a direct solve and checks approximate lasso on an orthogonal design.

The [budget tests](test_split_budget.m) check nested feature sets, validation tolerances, full and selected input equivalence, and inference when omitted columns contain missing values. See [refit experiments](../docs/TRADEOFF.md) for held-out evaluation.

To include the optional Python bridge, install [Optuna](../docs/TUNING.md) and run the following from the repository root.

```matlab
setup_SPLIT
test_split_tune(3)
```
