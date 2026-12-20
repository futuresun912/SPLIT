# SPLIT1 prediction at three training fractions

See [MIRFlickr and NUS-Scene](COVERAGE.md) for the other two datasets, source checks and assumptions.

[Method checks](CLAIMS.md) · [Paper](https://doi.org/10.24963/ijcai.2019/486) · [Data sources](BENCHMARKS.md#reproduce-prediction) · [Reproduction script](../benchmarks/benchmark_paper.m)

## Results

Each entry reports **AUC / accuracy**. The first numeric column takes the higher published number for each metric across SPLIT1 and SPLIT2 in Table 3. The control and selected predictor share the same partitions. Their values are means over five seeds. The final column gives sample standard deviations for the selected predictor.

| Dataset | Training | Table 3 | Control | Selected | SD |
| --- | ---: | ---: | ---: | ---: | ---: |
| Caltech101-20 | 10% | 0.991 / 0.982 | 0.99689 / 0.97699 | 0.99966 / 0.99372 | 0.00016 / 0.00105 |
| Caltech101-20 | 20% | 0.999 / 0.991 | 0.99942 / 0.99111 | 0.99988 / 0.99707 | 0.00006 / 0.00108 |
| Caltech101-20 | 30% | 0.999 / 0.991 | 0.99968 / 0.99467 | 0.99990 / 0.99665 | 0.00008 / 0.00255 |
| NUS-Object | 10% | 0.845 / 0.869 | 0.86970 / 0.89033 | 0.88548 / 0.89488 | 0.00277 / 0.00169 |
| NUS-Object | 20% | 0.870 / 0.888 | 0.88230 / 0.89734 | 0.89698 / 0.89935 | 0.00526 / 0.00279 |
| NUS-Object | 30% | 0.877 / 0.894 | 0.89266 / 0.90065 | 0.90166 / 0.90222 | 0.00348 / 0.00328 |

Both selected means exceeded the printed Table 3 values in **6 of 6** settings and the paired control in **6 of 6**. At the individual split level, both metrics improved over the control in 28 of 30 comparisons. In the other two splits AUC increased while accuracy decreased. These descriptive comparisons cover two of the four paper datasets. The original split identifiers were unavailable. Different partitions, transformations, validation rules and numerical updates can all affect the gap from Table 3. Reusing examples across splits also limits statistical interpretation.

## How the predictor is selected

[SPLIT_performance](../SPLIT_performance.m) fits SPLIT1 with the usual factorization and penalties. It uses spectral initialization, balanced line search and the optional zero-block recovery step. The regularization parameters are 1, 10 and 10 in code units, with relative tolerance 10⁻⁵. The topic count is 90% of the task count, rounded to the nearest integer and clipped to the valid range.

- **Control.** Each view uses the existing unit-normalized Gaussian representation with at most 256 labeled training landmarks. The terminal iterate is returned after convergence, a stall or 500 steps. This corresponds to candidate 11 of the existing grid at the default iteration cap. The control uses just this one configuration from the grid.
- **Additional choices.** The search evaluates checkpoints on the control trajectory, plus the original standardized columns with a per-view bias and a Gaussian map with up to 512 landmarks per view. These last two fits stop by 120 steps. The larger map is skipped when at most 256 rows are available. The selected model always comes from one fitted trajectory.
- **Validation.** Evaluate accepted steps 15, 30, 60, 120 and 240 when reached, plus the terminal step of every fit. [Calibration](../utils/split_calibrate.m) chooses one accuracy threshold rule shared across tasks on the validation rows. Maximize validation AUC plus accuracy. Omit single-class tasks from AUC and use accuracy alone if all are single-class. Resolve exact ties in evaluation order.
- **Cost.** The search uses at most 740 solver steps across three trajectories. These runs averaged 622.4 steps across the search and 39.0 at the retained checkpoint. The test score uses the retained factors and threshold once, without refitting on the validation set.

## Interpretation of sparsity

The predictor used the original standardized coordinates 14 times, the 256-landmark limit once and the larger map 15 times. All coefficient rows were active in 17 of 30 selected models, excluding bias rows. SPLIT1 encourages zeros in A. A nonzero row can survive even when many entries are zero, and every original column can affect a landmark representation. There is no post-fit mask in this experiment. To limit raw inputs, [SPLIT_budget](TRADEOFF.md) refits on subsets of original columns and [SPLIT_sparse](TUNING.md#original-feature-budgets) applies a post-fit mask. Both options are separate from the experiment above.

The selected checkpoint exposes A, B and H on the model. The selection trace reports active entries of A and B and active rows of Θ in the fitted coordinates. It excludes per-view bias rows from A and Θ counts.

## Protocol and reproduction

The experiment used GNU Octave 9.4, one OpenBLAS thread and seeds 42521–42525. The [loader](../utils/split_dataset.m) prepares the four tasks on all 2,386 Caltech101-20 images and seven tasks on 10,370 NUS-Object Train rows positive for at least one retained label. The official NUS-Object Test file is excluded.

Order groups of identical feature rows by a shared random key. Training uses the first 10%, 20% or 30% of groups. Keep ranks above 60% through 80% for validation, the final 20% for testing, and leave the intervening rows unused. The training subsets are nested within each seed. All views and tasks use the same row partitions. The loader fits no supervised feature transformations. Scaling, Gaussian widths and landmarks use training data only. Scores use unweighted task means. MATLAB may generate different partitions for the same seeds.

```matlab
setup_SPLIT
c = benchmark_paper('caltech',caltechFolder);
o = benchmark_paper('object',objectFolder);
% Each column is one training fraction. Average across seeds.
mean(reshape([o.auc],size(o)),1)
mean(reshape([o.acc],size(o)),1)
```

To inspect a single run, request the optional second output. It retains models and predictions in memory.

```matlab
setup_SPLIT
[r,e] = benchmark_paper('object',objectFolder,42521,0.30);
report = e{1}.report;
disp(report.trace(report.selected))
```
