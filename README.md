# SPLIT

MATLAB code for [Multiplicative Sparse Feature Decomposition for Efficient Multi-View Multi-Task Learning](https://doi.org/10.24963/ijcai.2019/486) by Lu Sun, Canh Hao Nguyen and Hiroshi Mamitsuka, IJCAI 2019.

SPLIT learns shared latent topics. Its feature and view factors multiply to form a sparse basis, and each task learns its own combination of topics.

[2019 source](https://github.com/futuresun912/SPLIT/tree/ee287757f9848b419e7ab8a65cc59ba5fa4f7360) · [Table 3 comparisons](PAPER.md) · [Paper checks](CLAIMS.md) · [Checks](https://github.com/futuresun912/SPLIT/actions/workflows/solver.yml) · [Prediction guide](PREDICTION.md) · [Benchmarks](BENCHMARKS.md)

[MIRFlickr and NUS-Scene experiments](COVERAGE.md)

## Quick start

Open the repository root in MATLAB or GNU Octave. The tests and demos generate their own data. No compiled extension is required.

```matlab
test_SPLIT
demo_exp            % synthetic classification with train-only standardization
demo                % synthetic regression with factor visualizations
benchmark_SPLIT     % fixed iteration timing for both variants
```

Run one repository at a time. AGILE and SPLIT share some script names and have different versions of `utils/standardize.m`.

## Fit the paper model

`X` is a T-by-V cell array. Each row describes one task with V aligned feature matrices. The T column vectors in `Y` can have different lengths across tasks. Keep each view's width consistent. Classification expects labels in {-1,+1}. For regression, use real-valued targets and set `flagRC` to false.

```matlab
addpath('utils')
opts = struct('lambda1',1,'lambda2',1,'eta',1,'numK',4, ...
    'flagA',false,'flagB',true,'flagRC',true,'flagRho','line', ...
    'balance',true,'nIter',500,'absTol',1e-5,'dbFlag',false);
[Xtrain,Xtest] = standardize(Xtrain,Xtest);
[theta,stats] = SPLIT_train(Xtrain,Ytrain,opts);
[labels,scores] = SPLIT_test(Xtest,theta,opts);
disp(stats.status)
```

Use `flagA=false` for SPLIT1 and `flagA=true` for SPLIT2. Keep `flagB=true` for both. Set `shared=true` only when every task has identical feature matrices in the same row order. The solver verifies equality before batching the computations. The example uses balanced line search to prevent increases in the recorded objective. Choose `numK` no larger than the smaller of the task count and the total standardized width. Omitting `balance` keeps the classic update path, which can increase the objective.

## Select a SPLIT1 predictor

For aligned binary tasks, [SPLIT_performance](SPLIT_performance.m) chooses one SPLIT1 model from original-coordinate and Gaussian landmark representations. Each fit uses balanced line search. Validation accuracy and AUC determine the retained checkpoint. Use separate 1-by-view cells of raw training, validation and test inputs. Rows of the −1/+1 matrices `Y` and `Yv` align with training and validation samples.

```matlab
[model,report] = SPLIT_performance(L,Y,V,Yv);
[labels,scores] = SPLIT_predict(model,Xtest);
disp(report.trace(report.selected))
```

The resulting model stores A, B and H at the selected step. [Paired experiments](PAPER.md) compare this preset with a fixed control and the published Table 3 means. The landmark maps can depend on every original column, even with zeros in A. Use the next option when the cost of acquiring input features matters.

## Limit the number of original features

Use [`SPLIT_sparse`](SPLIT_sparse.m) for aligned classification tasks. Here L, V and Xtest are 1-by-view cell arrays of raw inputs. The rows of `Y` and `Yv` contain the −1/+1 labels for training and validation respectively. Keep the test rows separate.

```matlab
addpath('utils')
opts = struct('maxFeatures',max(1,floor(0.30*sum(cellfun('size',L,2)))));
[model,report] = SPLIT_sparse(L,Y,V,Yv,opts);
small = cellfun(@(x,j) x(:,j),Xtest,model.columns,'UniformOutput',false);
[labels,scores] = SPLIT_predict(model,small,'selected');
disp(report.final(report.selected).active)
```

This example uses at most 30% of the original columns, rounded down with a minimum budget of one. You can also pass all columns to `SPLIT_predict(model,Xtest)`. The [sparse selection guide](TUNING.md#original-feature-budgets) explains which counts and validation scores are protected. The standard classifier search below has no raw feature limit.

## Search the full classifier grid

For aligned binary tasks, [SPLIT_select](SPLIT_select.m) uses validation data to choose one model. [SPLIT_predict](SPLIT_predict.m) applies the saved transforms and thresholds. The full search trains 12 candidates and includes optional feature maps, factor balancing and calibration. See the [worked example and solver options](PREDICTION.md).

## Optional tuning

[SPLIT_tune](SPLIT_tune.m) selects a stopping point on the validation set. Keep the balanced solver’s spectral start or compare it with ridge and approximate lasso subspaces. For automatic regularization search, enable Optuna in the [tuning guide](TUNING.md). The default tests, solvers and checkpoint selection run without Python.

## Repository layout

| Location | Purpose |
| --- | --- |
| [SPLIT_train.m](SPLIT_train.m), [SPLIT_test.m](SPLIT_test.m) | Core solver and task-specific prediction |
| [utils/](utils/) | Scaling, synthetic data and plotting |
| [eval/](eval/), [split_metrics.m](split_metrics.m) | Task-cell metrics and aligned matrix metrics |
| [tests/](tests/) | Regression checks behind the public test command |
| [benchmark_SPLIT.m](benchmark_SPLIT.m), [benchmark_prediction.m](benchmark_prediction.m) | Training time and paired prediction experiments |
| [benchmark_tuning.m](benchmark_tuning.m) | Compare stopping and initialization on NUS-Object |
