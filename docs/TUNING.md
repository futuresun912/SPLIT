# Validation-based tuning for SPLIT

[Quick start](../README.md) · [Prediction guide](PREDICTION.md) · [Benchmarks](BENCHMARKS.md)

Use [SPLIT_tune](../SPLIT_tune.m) to refine an aligned binary classifier. It keeps the feature map and target offset from the grid winner and preserves the topic count and penalty powers. Only the training and validation partitions enter the call. Save the whole selected model for inference.

## Original feature budgets

For a new fit on a smaller set of inputs, see the [SPLIT_budget example](../README.md#limit-the-number-of-original-features) and [paired comparisons](TRADEOFF.md). The following method caps deployed columns after fitting and adds separate checks on the support of A, B and Θ.

```matlab
setup_SPLIT
opts = struct('maxFeatures',max(1,floor(0.30*sum(cellfun('size',L,2)))));
[model,report] = SPLIT_sparse(L,Y,V,Yv,opts);
small = cellfun(@(x,j) x(:,j),Xtest,model.columns,'UniformOutput',false);
[labels,scores] = SPLIT_predict(model,small,'selected');
disp(report.final(report.selected).active)
```

[`SPLIT_sparse`](../SPLIT_sparse.m) goes directly to an original-coordinate fit, without a grid search. SPLIT1 candidate 5 uses per-column standardization fitted on labeled training rows and balanced line search. The default challenger reuses checkpoints from the spectral reference fit. Use the third output for the terminal cold reference under the same budget.

1. Fit the reference until the native stop or the step cap (500 by default). The terminal fit may still have a large residual. The first entry in `report.final` describes this fit.
2. Before masking any weights, count nonzero rows of Θ, nonzero entries of A and nonzero view–topic weights in B. Count exact nonzeros and exclude per-view bias rows. The default `preserveFactors=true` requires every count at an accepted checkpoint to be no larger than its reference value. This bounds counts only. The selected features can change.
3. Retain at most `maxFeatures` columns across views and at most the reference's native row count. Rank rows by the Euclidean norm of Θ across tasks in standardized coordinates. Bias terms remain. A lower limit adds a post-fit mask to the predictor, outside the paper objective. With no limit specified and the default factor check, accepted predictors retain all their native active rows.
4. Calibrate and score the resulting predictor on separate validation rows. The default `guard=true` requires at least the reference accuracy and, when defined, AUC. Rank eligible checkpoints by their sum, retaining the earlier candidate on ties. The reference is always available. These criteria give no lower bound on test scores.

Inspect `report.countNames`, `report.final(report.selected).counts` (before masking), `.active` (deployed columns), `.trace` and `.eligible`. `model.columns` lists the required raw indices in each view. Keep an n-by-0 matrix for a view with no retained columns. Per-view intercepts allow zero active features. This reduces the input width for inference. Training and stored parameter arrays still use the full width.

To compare starts, set `opts.starts = {'cold','ridge','lasso'}`. Optuna is optional. Setting `preserveFactors=false` relaxes the native support checks while keeping the column budget. Setting `guard=false` relaxes the validation checks. For direct use of `SPLIT_tune`, pass `maxFeatures` and explicitly set `guard=true` to enable both protections on a compatible map. Maps that mix raw coordinates cannot use this budget.

### Paired evaluation

```matlab
setup_SPLIT
[X,Y,g] = split_dataset('object',folder);
free = benchmark_sparse(X,Y,g,941:943,1);
limited = benchmark_sparse(X,Y,g,941:943,0.30);
```

Use `'fox'` for FOX and `'caltech'` for Caltech101-20, setting `folder` to the directory containing the corresponding files. [Data instructions](BENCHMARKS.md) describe the main datasets. [benchmark_sparse](../benchmarks/benchmark_sparse.m) partitions groups into 30% labeled training, 30% unused, 20% validation and 20% test. FOX groups identical images and applies its label-free descriptor filter to the whole corpus. NUS-Object uses the filtered Train pool. These new splits differ from the paper experiments.

Seeds 941–943 gave these three-split means on GNU Octave 9.4 with one BLAS thread. Each cell pairs test AUC and accuracy. The reference uses the same limit as the selected model. A 100% limit leaves native zeros intact. The last column counts runs in which a challenger replaced the reference.

| Dataset | Limit | Mean selected / total | Reference AUC / ACC | Selected AUC / ACC | Replacements |
| --- | ---: | ---: | ---: | ---: | ---: |
| FOX | 100% | 909.0 / 3458.0 | 0.97335 / 0.93651 | 0.97335 / 0.93651 | 0/3 |
| FOX | 30% | 909.0 / 3458.0 | 0.97335 / 0.93651 | 0.97335 / 0.93651 | 0/3 |
| Caltech101-20 | 100% | 897.3 / 3766.0 | 0.99989 / 0.99686 | 0.99989 / 0.99686 | 0/3 |
| Caltech101-20 | 30% | 897.3 / 3766.0 | 0.99989 / 0.99686 | 0.99989 / 0.99686 | 0/3 |
| NUS-Object | 100% | 628.3 / 634.0 | 0.87883 / 0.89184 | 0.87883 / 0.89184 | 0/3 |
| NUS-Object | 30% | 190.0 / 634.0 | 0.81535 / 0.87186 | 0.81535 / 0.87186 | 0/3 |

The terminal model won or tied in all 18 runs. On FOX and Caltech101-20 it already met the 30% limit on every split. On NUS-Object this limit cost about 0.063 test AUC. A stricter budget can sacrifice predictive information.

## Start with one fit

Use 1-by-V cells of views `L` and `V` for labeled training and validation. Keep rows aligned across views. Each column of `Y` or `Yv` holds one task with labels −1 and +1. This tuner supports the balanced solver with line search. If a classic candidate wins the grid, keep that model or use the balanced feature control returned by `SPLIT_select` for a separate experiment. The example keeps the classic winner. The remaining examples assume a balanced base model.

```matlab
setup_SPLIT
base = SPLIT_select(L,Y,V,Yv);
model = base;
if base.params.balance
    opts = struct();
    opts.starts = {'cold'};
    [model,report] = SPLIT_tune(base,L,Y,V,Yv,opts);
end
[labels,scores] = SPLIT_predict(model,Xtest);
[auc,acc,detail] = split_metrics(Ytest,scores,model.threshold);
```

Choose a tuning policy before evaluating `Xtest`. Use the exact training and validation data and row order that produced `base`. The initial selector has its own training cost. Once the mapping and base configuration are known, the one-start call above performs one additional fit.

To compare all starts, omit `opts` or set `opts.starts = {'cold','ridge','lasso'}`. To use only the terminal iterate, set `opts.checkpoints = []`. The original train, select and predict entry points retain their defaults.

## Stopping and selection

At each checkpoint the tuner recalibrates the decision threshold for validation accuracy. Its score is macro AUC plus binary accuracy, with accuracy alone if no task has both classes. It keeps the earliest best checkpoint and stops after two successive checks without improvement. A native solver stop or the iteration cap also ends a fit. The terminal iterate is always evaluated once. Ties between fits favor the first fit.

| Option | Default | Purpose |
| --- | --- | --- |
| `starts` | `{'cold','ridge','lasso'}` | Ordered subset of initializations |
| `cap` | `base.params.nIter` | Maximum iterations per finalist |
| `checkpoints` | 30, 60, 120, 240, 480, 960 below the cap | Iterations to evaluate in each final fit |
| `patience` | 2 | Consecutive checks without a better score. Zero continues to the native stop while still selecting a checkpoint |
| `guard` | `false` | Require both validation metrics to match or exceed those of the first finalist at its best checkpoint |
| `trials` | 0 | Zero disables search. Use 2–100 to include the original penalties and new proposals |
| `screen` | Smaller of 60 and the cap | Iteration limit for screening each proposal |
| `seed` | `base.seed` | Sampler seed offset by 991 |

```matlab
setup_SPLIT
best = report.final(report.selected);
disp(best.trace)           % validation results at each reached checkpoint
disp(model.iteration)      % retained weights
disp(best.steps)           % iterations actually run for this finalist
disp(report.totalSteps)    % all screens and finalists, excluding the grid
```

For example, with checks at 20, 40 and 80, two ties after an initial best at 20 stop the solver at 80 and return the weights from 20. The search can take more work than a single full fit even when the retained checkpoint is early.

## Optional Optuna search

The [Python helper](../scripts/optuna_suggest.py) needs Optuna in the environment used by MATLAB’s `system` command. Install it with `python3 -m pip install optuna==4.5.0` or use `python` on Windows. The tests in [tests/](../tests/README.md) include an optional end-to-end check.

```matlab
setup_SPLIT
opts = struct('trials',8,'screen',30,'seed',701);
opts.starts = {'cold'};
[model,report] = SPLIT_tune(base,L,Y,V,Yv,opts);
```

Optuna TPE proposes independent log-scale multipliers between 0.04 and 4 for λ₁, λ₂ and η. Trial zero uses the original values. Each proposal is evaluated at the same screening budget for every requested start. Their mean validation score goes to the sampler. Each start advances the original configuration and its strongest alternative to final training. Screening uses the terminal score. Finalists use the stopping rule above. All features and labels remain in MATLAB or Octave. The helper receives only the seed and validation scores and replays a short in-memory study on each call.

## Initialization details

[Warm-start coefficients](../utils/warm_proxy.m) use only transformed labeled training rows. Let D be the concatenated training views divided by the number of views. For half the squared residual loss, ridge uses λ = 0.1 ‖D‖²_F / min(n,d). Approximate lasso runs 32 accelerated proximal iterations with a shared L1 penalty of 0.03 max |DᵀY|, using the training targets after subtracting the model offset. Each proxy is computed once per tuning call.

`cold` denotes the balanced solver’s usual spectral start. A warm start uses the leading K left singular vectors of the proxy coefficients to initialize the topic basis. The solver balances the factors and refits the task weights. It falls back to spectral initialization if the proxy lacks rank, masks a complete view, or gives a zero task fit. The actual choice appears in `report.final(j).initialization`. The classic random solver is unchanged.

For low-level use, pass a features-by-tasks coefficient matrix in `opts.initTheta` to [SPLIT_train](../SPLIT_train.m). Use `opts.checkpoints` to record selected weights in `stats.checkpointTheta`, indexed by `stats.checkpoints`. With a nonempty checkpoint list, `opts.stopFcn(theta,k)` can return a logical scalar to stop at a nonterminal checkpoint. Training returns the last iterate. The tuner handles restoring the best one.

## Reproduce the NUS-Object comparison

After [preparing NUS-Object](BENCHMARKS.md), run the following command on the directory with the official Train files. Omit the third argument for the three comparisons without Python.

```matlab
setup_SPLIT
results = benchmark_tuning(folder,701:705,8);
```

Candidate 11 from the [selection grid](PREDICTION.md) fixes the unit-normalized Gaussian landmark map, six topics and SPLIT1 penalties (1, 10, 10). The reference uses the balanced solver with `revive=false` and a 1,000-step limit. The four comparisons are spectral start to the native stop, spectral start with early stopping, lasso with early stopping, and an eight-trial search with spectral initialization and 30 screening steps.

The benchmark assigns 30% of groups to labeled training, 20% to validation and 20% to testing. The remaining 30% are unused. It uses 10,370 filtered Train examples with at least one of the seven retained labels. It never trains or selects on the official Test set. Seeds are reproducible within a fixed runtime. MATLAB, Octave and BLAS variants can produce different splits or numerical trajectories.
