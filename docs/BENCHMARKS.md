# SPLIT benchmarks

The [paired MATLAB and Octave run](https://github.com/futuresun912/SPLIT/actions/runs/50507195988) tested [49df907](https://github.com/futuresun912/SPLIT/commit/49df907727f47de680260a54f00f30dfa82a0a2d). The additional tables below use an independent double-precision implementation where indicated. Original 2019 sample indices were unavailable. The experiments compare implementations on new paired splits. They do not establish an improvement over IJCAI Table 3 under its exact protocol.

## Fixed-iteration speed

Run `setup_SPLIT`, then `benchmark_SPLIT` from the repository root to time this checkout. For a paired comparison, extract the [original implementation](https://github.com/futuresun912/SPLIT/tree/ee287757f9848b419e7ab8a65cc59ba5fa4f7360) separately and run `benchmark_SPLIT('/absolute/path/to/original/SPLIT')`. The benchmark also checks the early weights and objective histories.

Each row uses 12 tasks, four views, 256 columns and 40 iterations of the default solver with early stopping disabled. The single-thread median is over three runs after a warm-up. Task-specific designs have 192–225 rows. Shared designs have 192 rows. The original always solves tasks separately. Timing includes input preparation in SPLIT_train and excludes data generation. Speedups are specific to these fixtures and runners.

| Runtime | Design | Variant | Original ms | Current ms | Speedup | Relative weight error |
|---|---|---|---:|---:|---:|---:|
| MATLAB | Task-specific | SPLIT1 | 59.41 | 37.21 | 1.597× | 1.31e-15 |
| MATLAB | Task-specific | SPLIT2 | 57.99 | 36.66 | 1.582× | 1.22e-15 |
| MATLAB | Shared | SPLIT1 | 54.95 | 7.32 | 7.512× | 2.74e-15 |
| MATLAB | Shared | SPLIT2 | 62.02 | 5.91 | 10.492× | 1.76e-15 |
| Octave | Task-specific | SPLIT1 | 108.90 | 86.66 | 1.257× | 1.03e-15 |
| Octave | Task-specific | SPLIT2 | 110.23 | 84.60 | 1.303× | 1.11e-15 |
| Octave | Shared | SPLIT1 | 99.80 | 41.33 | 2.415× | 2.55e-15 |
| Octave | Shared | SPLIT2 | 98.34 | 39.80 | 2.471× | 1.71e-15 |

## Reproduce prediction

Use the repository root as the working directory. Place data outside the checkout. Only raw data files are needed. The second command requires the official Test files in addition to Train.

```matlab
setup_SPLIT
d = '/path/to/data';
r = benchmark_prediction('caltech',d,201:205,500,false,.3,true);
r = benchmark_prediction('object',d,201:205,500,true,.3,true);
```

The last argument adds the matched release comparison. Omit it to run the 12 default candidates once. Change the sixth argument to .1 or .2 for smaller training budgets. For each run, inspect `r.split`, `r.index`, `r.report`, `r.methods` and `r.scores`. Optional external results are in `r.official` and `r.officialPositive`.

- [Caltech101-20.mat](https://raw.githubusercontent.com/Jeaninezpp/SMVSC/30885d612ca9368c54d910875b841ddafd2b3af2/Caltech101-20.mat) has 2,386 examples in six views. Retain all rows and create four binary tasks from classes 1, 2, 3 and 7.
- [NUS-WIDE-OBJECT](https://drive.google.com/drive/folders/1WDunEa59MOiKXcbDKNDwoD0sOSB6bAPe) needs the `ground truth` and `low level features` directories. Use the CH, CM55, CORR, EDH and WT files and the seven tasks in `split_dataset.m`. Mode `object` uses 10,370 official Train examples positive for at least one retained class. Mode `object-all` uses all 17,928 Train examples. The separate official Test has 12,072 examples. The Caltech101 and filtered NUS-Object tasks match the dimensions and class count ranges in Table 2.
- Extract [FOX.zip](https://drive.google.com/file/d/0B6PIPLNXk0o1Z18zYzQ3YjZkZnc/view) from Qian and Zhai's news corpus. It has 1,523 examples in 1,381 image groups. As in the AGILE benchmark, fixed descriptors remove constant image columns and retain words present in at least 1% of the full corpus. This vocabulary filter uses unlabeled feature statistics from the entire corpus. Interpret it as a fixed-corpus comparison.
- [Emotions and Yeast](https://github.com/futuresun912/MLC_Matlab/tree/23b28c2d93fed9125a1b094b3b4b9cbf27f15795/data) use emotions.mat and yeast.mat, with feature boundaries at 64 and 79 respectively.

### Protocol and controls

Group duplicate feature rows together, using the image alone for FOX. Sort groups by independent random keys from seeds 201–205, preserving within-group row order. All tasks use the same rows. Use the first 10%, 20% or 30% of groups for training and the last two fifths for validation and test. Boundaries round down. Other groups are unused. The paper describes per-task sampling, a wider hyperparameter search and a 1,000-iteration cap. Here both sides use a fixed 12-candidate search with a 500-iteration cap and relative tolerance of 1e-5. Many fits reach the cap. The benchmark populations and tasks are defined before splitting. Test labels are used only for evaluation once these populations are fixed. Five random splits can overlap and give descriptive comparisons.

- `split1` and `split2` use the demo regularization values, K=4 and zero threshold. The original experiment script omitted the variant flags.
- `released_grid` selects IDs 1–4 using zero thresholds throughout. `released_cal` selects them with validation calibration.
- `basic`, `no_rbf`, `features` and `full` select IDs 1–6, 1–9, 7–12 and 1–12 respectively. `full_zero` and `full_f1` keep the full winner and only change the final cut.
- `matched` uses the same maps, ranks, penalties, split, iteration cap and calibration as `full`, with the original factor updates on all 12 candidates. `full` changes the solver for IDs 5–12. This comparison holds search size constant. Wall times can differ. A complete search costs more than fitting one model.

### Held-out results at 30% training

[Download per-seed scores](benchmark_results.csv) for the matched and full searches. Dataset codes nus and allnus correspond to object and object-all.

Each entry shows the five-run mean for **matched → full**. Accuracy is averaged over all binary decisions. AUC and positive-class F1 are macro averages. MATLAB uses the checked-in solver. The NUS results use the independent NumPy/SciPy implementation on the original feature files. Numerical differences can affect selection. Across the four datasets run with both implementations, the full selector chose the same ID on 18 of 20 splits. The two differences were on Emotions. The table uses MATLAB values for those four datasets.

| Dataset | Implementation | AUC | Accuracy | Macro F1 | Exact match |
|---|---|---:|---:|---:|---:|
| NUS-Object | NumPy | 0.88326 → 0.89492 | 89.37% → 90.02% | 0.4878 → 0.5862 | 45.18% → 49.19% |
| Caltech101 | MATLAB | 0.99979 → 0.99996 | 99.54% → 99.76% | 0.9797 → 0.9876 | 98.16% → 99.04% |
| Emotions | MATLAB | 0.81522 → 0.82190 | 78.43% → 79.58% | 0.6037 → 0.6197 | 25.88% → 27.39% |
| FOX | MATLAB | 0.99572 → 0.99711 | 97.40% → 97.91% | 0.9341 → 0.9484 | 91.38% → 92.90% |
| Yeast | MATLAB | 0.66843 → 0.67290 | 79.45% → 78.62% | 0.3210 → 0.3840 | 12.52% → 14.13% |

During the five NUS-Object runs the enhanced selector picked ID 11 four times and ID 10 once. All five improved in both AUC and accuracy over the matched release grid. Restricting the enhanced selector to IDs 1–9 yielded 0.89133 AUC and 89.73% accuracy. With IDs 1–6 alone it reached 0.88152 and 89.10%. On Caltech101 the basic mode already performed near the ceiling. The Yeast results show a trade-off between binary accuracy and positive-class F1.

In the independent implementation, 34 of the 50 full winners and 42 of the 50 matched winners reached 500 iterations. These comparisons measure performance at a fixed iteration budget. Five overlapping splits are insufficient to establish statistical significance.

### Additional checks in double precision

The independent implementation also evaluates the smaller training budgets. This table uses the same aligned split protocol and candidate grids as above. Each pair gives AUC / binary accuracy. The last column reports sample standard deviations.

| Dataset | Training | Matched | Full | Full sample SD |
|---|---:|---:|---:|---:|
| NUS-Object | 10% | 0.86955 / 89.04% | 0.87190 / 89.11% | 0.00563 / 0.26% |
| NUS-Object | 20% | 0.87911 / 89.19% | 0.88503 / 89.80% | 0.00548 / 0.18% |
| NUS-Object | 30% | 0.88326 / 89.37% | 0.89492 / 90.02% | 0.00336 / 0.27% |
| Caltech101 | 10% | 0.99976 / 99.37% | 0.99980 / 99.50% | 0.00015 / 0.21% |
| Caltech101 | 20% | 0.99983 / 99.56% | 0.99993 / 99.72% | 0.00009 / 0.14% |
| Caltech101 | 30% | 0.99979 / 99.54% | 0.99996 / 99.76% | 0.00006 / 0.18% |

On the full official NUS Test set, the training population matters. The same 12,072 examples were evaluated with each of the five fitted predictors per strategy. All figures below use 30% of the specified Train pool, so changing the pool also changes the number of labeled examples.

| Train pool | Training rows | AUC, matched → full | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: | ---: |
| object | 3,111 | 0.86072 → 0.87139 | 91.21% → 91.19% | 0.4166 → 0.5003 |
| object-all | 5,378 | 0.85724 → 0.87247 | 92.51% → 93.15% | 0.2863 → 0.3958 |

The first pool excludes all-negative training rows for the seven retained tasks. Full-model AUC and F1 improve on official Test, while accuracy is slightly lower than matched. The second pool includes all negatives. It improves all three measures relative to its own matched control. Selecting operating points for a new application requires validation data representative of its class mix.

These tables predate the zero-block recovery check. The [archived code](https://github.com/futuresun912/SPLIT/tree/77189154793dd2be1ce4f667c70eddfc9770dbbd) and [solver guide](PREDICTION.md) describe the exact comparison. Look at `r.report{k}(i).revivals` for any activated blocks on new runs.

The task-cell evaluation helpers now compute unsmoothed positive-class F1 and pool counts for micro F1. A task with no true or predicted positives contributes zero to macro F1. AUC omits single-class tasks. The real-data benchmark already used the separate matrix metrics.
