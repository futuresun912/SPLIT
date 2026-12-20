# SPLIT on MIRFlickr and NUS-Scene

[Results for Caltech101-20 and NUS-Object](PAPER.md) · [Paper](https://doi.org/10.24963/ijcai.2019/486) · [Supplement](https://www.bic.kyoto-u.ac.jp/pathway/canhhao/papers/SPLIT_sup.pdf) · [Benchmark](../benchmarks/benchmark_paper.m)

Each entry gives **AUC / accuracy**. The reference is the higher published value of each metric across SPLIT1 and SPLIT2 in Table 3. The selected column uses SPLIT1 with the same validation procedure as the other two datasets. The control uses the terminal 256-landmark fit. Values are means over five grouped splits. SD is the sample standard deviation across splits. The last column shows mean exact zero fractions for entries of A and B.

| Dataset | Labeled | Table 3 | Selected | SD | Control | Zeros in A / B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MIRFlickr | 10% | 0.639 / 0.792 | 0.78705 / 0.81622 | 0.00386 / 0.00289 | 0.77126 / 0.80939 | 0.46% / 0.00% |
| MIRFlickr | 20% | 0.656 / 0.795 | 0.80460 / 0.82235 | 0.00439 / 0.00178 | 0.79682 / 0.81850 | 0.14% / 0.00% |
| MIRFlickr | 30% | 0.667 / 0.798 | 0.81230 / 0.82452 | 0.00439 / 0.00348 | 0.80719 / 0.82263 | 0.03% / 0.00% |
| NUS-Scene | 10% | 0.782 / 0.864 | 0.79990 / 0.86687 | 0.00265 / 0.00153 | 0.76928 / 0.85821 | 6.42% / 0.00% |
| NUS-Scene | 20% | 0.792 / 0.865 | 0.81316 / 0.87036 | 0.00226 / 0.00066 | 0.79413 / 0.86663 | 1.22% / 0.00% |
| NUS-Scene | 30% | 0.800 / 0.868 | 0.82031 / 0.87213 | 0.00149 / 0.00118 | 0.80543 / 0.87055 | 0.37% / 0.00% |

All rows of the product were active in 30 of 30 fits, excluding bias terms. The selected models can be nearly dense. This prediction experiment provides no guarantee of raw feature removal. For raw input limits, compare [refitting on selected columns](TRADEOFF.md) with [post-fit masking](TUNING.md#original-feature-budgets). In landmark models, support refers to mapped coordinates. It cannot be read as the number of original descriptors needed at inference.

## Evaluation

GNU Octave 9.4 used one BLAS thread and seeds 42521–42525. Each split orders groups of identical inputs by a random key. Labeled groups are the first 10%, 20% or 30%. SPLIT uses the labeled training rows only. The 60–80% interval supplies validation labels and the last 20% supplies test labels. Validation selects the model and decision threshold. No held-out test labels are used to rank candidates.

These are new splits of reconstructed datasets. Neither the original feature files nor the original split indices were available for an exact match. Dataset construction uses the full source population to define the tasks and eligible images before splitting. Different population definitions, feature transformations and validation budgets can affect the comparison with the published means. The splits overlap, so the differences do not establish statistical significance.

## MIRFlickr

Download [Toronto's flickr_data.tar.gz](https://www.cs.toronto.edu/~nitish/multimodal/flickr_data.tar.gz) from [Srivastava and Salakhutdinov](https://www.cs.toronto.edu/~nitish/multimodal/index.html). From the repository root, use Python 3.9 or later with NumPy and SciPy. The [converter](../scripts/prepare_mirflickr.py) reads just the required arrays and verifies their numeric digests. It also accepts an extracted directory containing `labels.npy` and `image/labelled`. Use a new output filename.

```sh
mkdir -p data
python3 scripts/prepare_mirflickr.py /path/to/flickr_data.tar.gz data/mir.mat
```

The two [MPEG-7 descriptors](https://www.cs.toronto.edu/~nitish/multimodal/data/README.txt) are the 150-dimensional edge histogram and the 43-dimensional homogeneous texture vector. The supplement describes 15 relevant labels. The public annotation files contain 14 explicit `_r1` flags. No separate `lake_r1` flag was available. Of 12,682 images with an explicit relevance flag, we retain tasks with at least 5% positives and images with at least one retained label. This yields 11,262 rows in 11,261 groups, eight tasks and 668–7,849 positives per task. The sample count, dimensions and class ranges match the paper. The 24 ordinary annotations used for other MIRFlickr experiments define a different task.

## NUS-Scene

Extract [NUS-WIDE-SCENE.rar](https://drive.google.com/file/d/19ZGAlwOWxXxW-mQQCBtr-haGtcp1KaUm/view) under `data/`. The [loader](../utils/load_nus_scene.m) gives the archive digest and checks the Train arrays in `ground truth` and `low level features`. Of 33 labels, 15 occur in at least 5% of 17,463 Train images. Filtering to images with at least one retained label leaves 16,404 rows. The official Test files are unused.

The supplied descriptors have 64, 225, 144, 73 and 128 columns. The paper lists 629 features in total. For the table above, we omitted the final coordinate of each view. **All five omitted coordinates vary.** The original omissions are unknown. Use `nus-scene-native` for the full 634 columns. The 629-column reconstruction and native mode keep the same rows and tasks.

At seed 42521 and 10% labeled, the AUC / accuracy pair was 0.79935 / 0.86813 with 629 columns and 0.79955 / 0.86829 with 634. This single sensitivity check is separate from the five-split table. All NUS-Scene training paths reached the iteration cap. Reported scores evaluate validation-selected checkpoints and do not imply convergence.

## Run the experiment

```matlab
setup_SPLIT
mir = benchmark_paper('mirflickr','data');
scene = benchmark_paper('nus-scene','data/NUS-WIDE-SCENE');

% One native-width sensitivity check
native = benchmark_paper('nus-scene-native','data/NUS-WIDE-SCENE',42521,.1);
```

The optional second output contains fitted models and predictions. Request it for one seed and fraction at a time to limit memory. Random number generators can differ across MATLAB and Octave.
