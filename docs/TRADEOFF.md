# How many input columns does SPLIT need?

[`SPLIT_budget`](../SPLIT_budget.m) can trade a small change in prediction quality for fewer input measurements. On four datasets, validation chose 60% of the original columns in 17 runs and 80% in three. This removed **37.12% of input columns** on average. Mean test AUC changed from **0.883542 to 0.883289** and accuracy from **0.898880 to 0.898956**.

Use a single integer budget for a hard deployment limit. Use several widths when the input count is negotiable. [`SPLIT_sparse`](TUNING.md#original-feature-budgets) remains useful when the primary requirement is to constrain support counts in the original SPLIT1 factors.

## Fit and predict

Use aligned raw training views `L`, validation views `V` and test views `Xtest` as row cells. Labels are examples by tasks and take values −1 and +1. Shuffle training rows jointly before fitting, keeping duplicate groups together when splitting data.

```matlab
d = sum(cellfun('size',L,2));
limits = max(numel(L),floor(d*[60 80 100]/100));
[m,q] = SPLIT_budget(L,Y,V,Yv,limits);
disp([q.budgets(:) q.validation q.eligible])
disp(q.budgets(q.selected))

% In production supply only these original columns, in this order.
small = cellfun(@(x,c)x(:,c),Xtest,m.columns,'UniformOutput',false);
[labels,scores] = SPLIT_predict(m,small,'selected');
[~,check] = SPLIT_predict(m,Xtest);
assert(isequal(scores,check))
```

1. Fit SPLIT1 for up to 15 updates on standardized training views. Rank each view's columns by the Euclidean norm of the corresponding row of `Theta = (A .* B(group,:)) * H`, excluding biases.
2. Interleave the rankings by `(rank − 1) / view width`, breaking ties by original column index. Budgets are sorted, unique integers between the number of views and `d`. Each subset contains at least one column per view.
3. Refit from the retained raw inputs. Each budget compares the basic linear representation and a Gaussian map using up to 512 training landmarks per view. Both paths use the existing SPLIT1 solver with at most 120 updates. Select by validation AUC plus accuracy with a validation-calibrated threshold.
4. Choose the smallest budget whose validation losses relative to the widest supplied budget are at most 0.005 AUC and 0.002 accuracy. Change these tolerances with the sixth argument `[maxAUCLoss maxAccuracyLoss]`. If validation AUC is undefined for every task, selection uses accuracy alone.

Training sees all input columns during screening. The final model fits scaling, normalization and any landmarks on the retained columns only. For all 60 refits, full-width inference, selected-only inference and full inputs with every omitted column set to NaN gave identical scores and labels. The count is how many original columns the deployed model accepts in selected mode. Even a retained column with zero linear weight counts toward the budget.

## Paired test results

Each cell gives **mean AUC / accuracy** over five grouped splits at 30% labeled training. AUC averages taskwise ranks with half credit for ties, and accuracy averages binary decisions across examples and tasks. The headline averages each dataset and split equally, including each run's fraction of input columns removed. The [CSV](budget.csv) also reports sample standard deviations, macro F1, actual input counts and factor support.

| Dataset | Original width | Full search | 80% refit | 60% refit | Automatic | Mean inputs, automatic |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Caltech101-20 | 3,766 | 0.99990 / 0.99665 | 0.99992 / 0.99644 | 0.99993 / 0.99718 | 0.99993 / 0.99718 | 2,259 |
| NUS-Object | 634 | 0.90166 / 0.90222 | 0.90152 / 0.90191 | 0.90089 / 0.90149 | 0.90097 / 0.90141 | 405.4 |
| MIRFlickr | 193 | 0.81230 / 0.82452 | 0.81261 / 0.82432 | 0.81154 / 0.82471 | 0.81276 / 0.82500 | 130.6 |
| NUS-Scene | 629 | 0.82031 / 0.87213 | 0.82032 / 0.87238 | 0.81949 / 0.87224 | 0.81949 / 0.87224 | 377 |

The full search uses the existing four-argument `SPLIT_performance` pipeline. Its selected scores matched the full-width compact refit exactly in all 20 comparisons. This empirical agreement can change on other partitions. The fixed 80% refit stayed within both loss tolerances on all 20 test sets. Automatic selection exceeded the accuracy tolerance twice, on NUS-Object seed 42525 (−0.00338) and NUS-Scene seed 42521 (−0.00252). The tolerances govern validation. Accuracy can also hide losses on rare positives. For MIRFlickr seed 42523 the automatic model gained 0.00411 accuracy but lost 0.06161 macro F1.

## What accounts for the improvement?

The earlier `SPLIT_sparse` fits a basic model and then caps its active original inputs, guarding factor support counts and validation metrics relative to its own masked reference. The new procedure can choose a nonlinear refit. To check the ranking separately, an additional random control draws the same number of columns per view as the 60% refit, then runs the same compact search.

| Dataset | Mean inputs, guarded / refit | Guarded 60% | Random 60% | Ranked 60% |
| --- | ---: | ---: | ---: | ---: |
| Caltech101-20 | 894.4 / 2,259 | 0.99979 / 0.99665 | 0.99989 / 0.99561 | 0.99993 / 0.99718 |
| NUS-Object | 380 / 380 | 0.86548 / 0.88496 | 0.89910 / 0.90010 | 0.90089 / 0.90149 |
| MIRFlickr | 115 / 115 | 0.79317 / 0.81600 | 0.80371 / 0.82153 | 0.81154 / 0.82471 |
| NUS-Scene | 377 / 377 | 0.76916 / 0.86138 | 0.81879 / 0.87174 | 0.81949 / 0.87224 |

At the same 60% cap, refitting improved AUC on all 20 splits and accuracy on 18, with one tie and one loss. On Caltech the earlier guard actually used far fewer columns and remains a strong choice for aggressive pruning. The other three datasets used identical counts across all three 60% methods. Against one matched random draw per split, the training-based ranking gained 0.00259 AUC and 0.00166 accuracy on average. It won 17 of 20 AUC comparisons and 16 of 20 accuracy comparisons. The larger differences from the earlier guard combine the effects of ranking, feature mapping and refitting.

**Input savings and factor sparsity measure different things.** The automatic model chose the landmark representation in 17 of 20 runs. All its B entries were nonzero across the 20 runs. On NUS-Object, MIRFlickr and NUS-Scene, fewer than 1% of A entries were zero on average for each dataset. The refits impose no support constraint on the factors. In the CSV, `zeroA`, `zeroB` and `zeroRows` refer to exact zeros in the fitted coordinates, excluding bias rows and measured before the earlier guard's final mask. Landmark coordinates can be dense despite fewer input columns. Refitting several widths adds training work, and a smaller input count alone establishes no latency or model-size reduction.

## Reproduce

Follow the [Caltech and NUS-Object](PAPER.md) and [MIRFlickr and NUS-Scene](COVERAGE.md) preparation notes. From the repository root, replace the example directories with your own.

```matlab
setup_SPLIT
r = benchmark_budget('mirflickr','data',42521:42525,true);
disp(r(1).refit(r(1).selected))
```

The [benchmark](../benchmarks/benchmark_budget.m) accepts `caltech`, `object`, `mirflickr` and `nus-scene`. The fourth argument enables all controls. Omit it to run only the three refits and automatic selection. GNU Octave 9.4 with one BLAS thread ordered duplicate groups by random keys for seeds 42521–42525. The first 30% supplied labeled training, groups from 60% to 80% supplied validation and the last 20% supplied testing. The intervening 30% were unused. The random control uses seed + 10000. MATLAB can produce different partitions with the same seed.

These are paired replays of previously studied splits. Prior full-width controls were available when the compact search was designed. Test labels did not enter ranking, fitting, calibration or budget choice. The splits overlap, the original paper partitions were unavailable, and the NUS-Scene 629-column reconstruction assumes one omitted coordinate per view. Small changes cannot establish statistical significance or an exact reproduction of Table 3.
