# SPLIT

MATLAB code for [Multiplicative Sparse Feature Decomposition for Efficient Multi-View Multi-Task Learning](https://doi.org/10.24963/ijcai.2019/486) by Lu Sun, Canh Hao Nguyen and Hiroshi Mamitsuka, IJCAI 2019.

SPLIT learns shared latent topics. Its feature and view factors multiply to form a sparse basis, and each task learns its own combination of topics.

[2019 source](https://github.com/futuresun912/SPLIT/tree/ee287757f9848b419e7ab8a65cc59ba5fa4f7360) · [Paper checks](docs/CLAIMS.md) · [Table 3 comparisons](docs/PAPER.md) · [Dataset coverage](docs/COVERAGE.md) · [CI](https://github.com/futuresun912/SPLIT/actions/workflows/solver.yml)

## Quick start

Open the repository root in MATLAB or GNU Octave. These commands use synthetic data and require no compiled extension.

```matlab
setup_SPLIT
test_SPLIT
demo_exp            % synthetic classification with train-only standardization
demo                % synthetic regression with factor visualizations
benchmark_SPLIT     % fixed iteration timing for both variants
```

Run `setup_SPLIT` once per session to use helpers, tests and benchmarks. The public model functions load their own dependencies. Use separate sessions for AGILE and SPLIT because their demos and some helpers share names.

## Fit the paper model

Use task-by-view cell arrays `Xtrain` and `Xtest`. Each matrix has examples in rows and features in columns. Align the rows across views within a task and keep each view's width fixed. Each `Ytrain{t}` is a column of targets. Set `numK` no higher than the smaller of the task count and total standardized width. Use −1/+1 for classification or real-valued targets with `flagRC=false` for regression.

```matlab
opts = struct('lambda1',1,'lambda2',1,'eta',1,'numK',4, ...
    'flagA',false,'flagB',true,'flagRC',true,'flagRho','line', ...
    'balance',true,'nIter',500,'absTol',1e-5,'dbFlag',false);
[Xtrain,Xtest] = standardize(Xtrain,Xtest);
[theta,stats] = SPLIT_train(Xtrain,Ytrain,opts);
[labels,scores] = SPLIT_test(Xtest,theta,opts);
disp(stats.status)
```

Set `flagA=false` for SPLIT1 or `true` for SPLIT2. Keep `flagB=true` for both. Balanced line search prevents objective increases. Set `shared=true` only when all tasks have identical feature matrices in the same row order.

## Predict on aligned binary tasks

Supply raw inputs as 1-by-view cell arrays for training (`L`), validation (`V`) and testing (`Xtest`). Shuffle training rows jointly across views and labels. Use one row per example and one column per task in the −1/+1 label matrices `Y` and `Yv`. Keep the test set separate during selection.

```matlab
[model,report] = SPLIT_performance(L,Y,V,Yv);
[labels,scores] = SPLIT_predict(model,Xtest);
```

This SPLIT1 preset selects a checkpoint using validation accuracy and AUC. It compares original coordinates with Gaussian landmark maps. A sparse factor in a landmark map can still depend on every original column.

See the [classifier grid](docs/PREDICTION.md) for `SPLIT_select` and [warm starts and tuning](docs/TUNING.md) for `SPLIT_tune`. Only the optional Optuna search needs Python during fitting.

## Limit the number of original features

[`SPLIT_budget`](SPLIT_budget.m) ranks columns on training data, keeps at least one per view and refits SPLIT1 for each requested width. This example tries 60%, 80% and all columns. It selects the smallest width whose validation AUC and accuracy fall by at most 0.005 and 0.002, respectively, relative to the widest refit. For a hard limit, pass a single integer between the view count and the total width.

```matlab
d = sum(cellfun('size',L,2));
budgets = max(numel(L),floor([.6 .8 1]*d));
[model,report] = SPLIT_budget(L,Y,V,Yv,budgets);
disp(report.budgets(report.selected))
small = cellfun(@(x,j) x(:,j),Xtest,model.columns,'UniformOutput',false);
[labels,scores] = SPLIT_predict(model,small,'selected');
```

Across [20 paired splits on four datasets](docs/TRADEOFF.md), this rule used **37.1% fewer input columns** on average. Mean test AUC / accuracy was 0.88329 / 0.89896, compared with 0.88354 / 0.89888 for full-width `SPLIT_performance`. The tolerance applies only to validation. Every selected B matrix remained dense.

To cap input columns after training and constrain factor support counts, use [`SPLIT_sparse`](docs/TUNING.md#original-feature-budgets).

## Repository layout

| Location | Contents |
| --- | --- |
| Root | Solver, prediction and selection APIs, setup, demos and main test |
| [utils/](utils/) and [eval/](eval/) | Preprocessing, solver helpers and evaluation metrics |
| [tests/](tests/) | Regression tests and [test instructions](tests/README.md) |
| [benchmarks/](benchmarks/) | Runtime checks and [paired experiments](benchmarks/benchmark_paper.m) |
| [scripts/](scripts/) | Optional Optuna bridge and dataset preparation |
| [docs/](docs/) | [Benchmarks](docs/BENCHMARKS.md), usage guides and experimental protocols |

## Citation

If you use SPLIT in your research, please cite the following paper.

```bibtex
@inproceedings{ijcai2019p486,
  author    = {Sun, Lu and Nguyen, Canh Hao and Mamitsuka, Hiroshi},
  title     = {Multiplicative Sparse Feature Decomposition for Efficient Multi-View Multi-Task Learning},
  booktitle = {Proceedings of the Twenty-Eighth International Joint Conference on Artificial Intelligence, {IJCAI-19}},
  editor    = {Kraus, Sarit},
  publisher = {International Joint Conferences on Artificial Intelligence Organization},
  year      = {2019},
  pages     = {3506--3512},
  doi       = {10.24963/ijcai.2019/486},
  url       = {https://doi.org/10.24963/ijcai.2019/486}
}
```
