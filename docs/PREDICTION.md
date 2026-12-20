# SPLIT solver and prediction guide

[Quick start](../README.md) · [Paired benchmarks](BENCHMARKS.md)

## Core solver

SPLIT1 uses `flagA=false` (p=1). SPLIT2 uses `flagA=true` (p=2). Both set `flagB=true` (q=2). The release uses the concatenated design divided by V, the factors W = A .* B(viewIndex,:) and theta = W * H, and half the squared residual plus the three penalties. Supply positive regularization coefficients. `flagRho='fix'` accepts `rho_A` or `rho`. Use line search unless the fixed step is known to be safe.

The default solver retains random initialization and the original sequence of factor updates. It uses a matrix gradient, an exact quadratic remainder for backtracking and cached projections for the loss. Set `shared=true` when all tasks have identical design matrices in the same row order. The solver checks equality before batching the gradient and ridge solves. Keep it off for task-specific designs. `stats.time` is CPU time. `stats.wallTime`, `iterations`, `status`, `backtracks` and `restarts` expose the stopping behavior.

## Optional solver for prediction

`balance=true` preserves the model and objective but changes initialization and the optimization path. It starts from the leading left singular vectors of the feature-target cross product and requires K no larger than the number of tasks or features. After the A step it keeps each trial block w fixed while minimizing its two penalties. For a block of view v and topic k,

```text
b = ((lambda1/lambda2) * sum(abs(w).^p))^(1/(p+q))
a = w/b
```

A zero block uses a=b=0. This gives the stationarity relation in Eq. (8). After the ridge update, a reciprocal topic scaling reduces the penalties at fixed predictions. Backtracking can grow its trial step and retries without momentum after an objective increase. The problem remains nonconvex. Different initializations or floating point reductions can lead to different solutions. A lower training objective alone does not ensure better predictions.

For balanced line search, a view and topic can both have zero factor entries. Their product then masks a useful gradient. At a tentative stopping point the solver tests a direction in the product matrix, refits H and accepts a block only if the full penalized objective decreases. `stats.revivals` counts accepted blocks. Set `opts.revive=false` in either `SPLIT_train` or `SPLIT_select` to reproduce the earlier balanced stopping rule. This check is inactive in the classic solver and for fixed steps or a fixed iteration count.

## Prediction with aligned binary tasks

Use one 1-by-V cell array per partition and samples-by-tasks label matrices. Split examples first and shuffle training rows jointly across views and tasks. Hold out test features and labels until prediction. The selector fits transforms on the labeled training rows and uses validation labels for selection and calibration. Remaining unlabeled examples are unused.

```matlab
setup_SPLIT
opts = struct('mode','full','seed',201,'nIter',500,'absTol',1e-5);
[model,report,controls] = SPLIT_select(Xtrain,Ytrain,Xval,Yval,opts);
[labels,scores] = SPLIT_predict(model,Xtest);
[auc,accuracy,detail] = split_metrics(Ytest,scores,model.threshold);
disp(report(model.index))
save('fitted_split.mat','model')
```

Save the whole model to retain its preprocessing, offset and decision thresholds. Deployment evaluates the selected predictor once. Training cost grows with the number of candidates.

| Mode | IDs | Candidates |
| --- | --- | --- |
| classic | 1–4 | Release updates on standardized features with per-view bias |
| basic | 1–6 | Adds two balanced fits on the same features |
| no_rbf | 1–9 | Adds row normalization and signed square roots |
| full (default) | 1–12 | Also considers Gaussian landmark features |

Set `opts.solver='release'` to compare the entire grid under the original updates. By default IDs 1–4 use those updates and IDs 5–12 use the balanced solver. The table gives the ordered grid with lambda1=1 and q=2. Fractional ranks are rounded and clipped to available dimensions with a minimum of one.

| IDs | Map | p, in order | K | lambda2 | eta |
| --- | --- | --- | --- | --- | --- |
| 1–2 | basic | 1, 2 | 4 | 1 | 1 |
| 3–4 | basic | 1, 2 | 0.7 T | 1000 | 100 |
| 5–6 | basic | 1, 2 | 0.9 T | 10 | 10 |
| 7 | bal | 1 | 0.9 T | 10 | 10 |
| 8–9 | root | 1, 2 | 0.9 T | 1 | 1 |
| 10 | rbf | 1 | 0.9 T | 10 | 10 |
| 11–12 | unit | 1, 2 | 0.9 T | 10 | 10 |

- `basic` standardizes columns and adds one bias per view. Other profiles center transformed features and targets, restoring the training target means at prediction.
- `bal` standardizes columns then normalizes nonzero rows to length 10. `root` takes a signed square root of the raw features before the same normalization.
- `rbf` and `unit` start from standardized features. Only `unit` normalizes rows before computing distances. Each view uses its first min(256, training size) training rows as landmarks. For squared distance d the feature is exp(-3d / median training-to-landmark squared distance), followed by column standardization. A floor protects zero denominators. These are optional feature maps outside the paper's original input pipeline.

Selection maximizes mean validation AUC plus mean validation binary accuracy, preferring earlier entries on ties. AUC gives ties half credit and omits single-class tasks. If no task has both classes, selection uses accuracy alone. One shared threshold rule is fitted across tasks, with 14 choices in order. They are zero, both signs of 0.1, 0.25, 0.5 and 0.75 times validation score standard deviations (negative first), and 0.2, 0.4, 0.6, 0.8 or 1 times training label means.

`opts.calibration` defaults to `'accuracy'`. Set it to `'none'` for zero or `'macroF1'` for a validation F1 cut after model selection. The report and diagnostic controls keep the original selection criteria. Macro F1 averages positive-class F1 across tasks with an empty denominator scored as zero. Exact match requires every label to be correct for a row. See [BENCHMARKS.md](BENCHMARKS.md) for data sources, reproduction commands and paired results.
