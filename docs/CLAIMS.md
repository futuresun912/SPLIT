# What the SPLIT implementation verifies

[Paper](https://ijcai.org/Proceedings/2019/0486.pdf) · [Solver](../SPLIT_train.m) · [Structural checks](../benchmarks/check_SPLIT_claims.m) · [Prediction experiments](BENCHMARKS.md)

## Model and optimization

| Paper result | Implementation and scope |
| --- | --- |
| Shared latent topics, Eqs. 1–5 | Each task uses its own concatenated design divided by the number of views. The model expands each nonnegative view weight across its feature block, computes `W = A .* B(group,:)`, then returns `Theta = W * H`. The rank is at most K. A reduction in rank requires K below the smaller matrix dimension. The API still returns a dense coefficient matrix. |
| Sparse features and view weights, Secs. 3–4 | SPLIT1 applies soft thresholding to individual entries of A. SPLIT2 uses a squared penalty and can retain small nonzeros. B contains one weight per view and topic. A feature is absent from the final predictor in model coordinates only when its row in Theta vanishes across all tasks. |
| Joint penalty, Theorem 1 | The check below recomputes the per-block balance and the penalty after eliminating the scale ambiguity at fixed W. This verifies the identities under the code's normalization. A finite iterate need not be a global minimizer. |
| Updates, Eqs. 9–13 | The A update uses the gradient of the smooth loss and a step-scaled threshold for SPLIT1. The classic B update enforces Eq. 8. H is a ridge solve in K dimensions. Optional balancing rescales the factors after that solve while preserving Theta. |
| Objective descent, Proposition 1 | Use `balance=true` and `flagRho='line'` for a nonincreasing recorded objective. A rising trial triggers a retry without momentum. If it still rises, the solver keeps all previous factors and increments `stats.rejections`. A native stop on that step reports `stalled`. The classic accelerated path preserves the 2019 updates and can increase the objective. Fixed steps also lack this safeguard. |
| Linear scaling, Sec. 5 | For fixed K, bounded backtracking and fixed iteration count, dense products scan data linearly in the total number of input entries. Forming the projected designs alone costs O(NdK) for N task rows and d columns. Independent ridge systems add O(NK² + TK³) for T tasks. Identical designs allow batching. Initial SVD, optional block recovery, kernel construction and model selection have separate costs. |

With q = 2 and p = 1 or 2, both the 2019 code and this solver minimize half the residual sum of squares plus the following penalties.

$$
\frac{\lambda_1}{p}\sum_{i,k}|A_{ik}|^p
+\frac{\lambda_2}{2}\sum_{v,k} B_{vk}^2
+\frac{\eta}{2}\|H\|_F^2.
$$

When comparing with Eq. 6 using the full squared loss and unscaled penalties, the corresponding coefficient of the A penalty is twice the code's lambda1 divided by p. The B and H coefficients stay unchanged. For one view-topic block with feature vector a, weight b and product w = ba, the code uses the balance relation and minimized block penalty

$$
\lambda_2 b^2 = \lambda_1\|a\|_p^p,\qquad
P(w)=\left(\frac1p+\frac12\right)
\lambda_2^{p/(p+2)}
\left(\lambda_1\|w\|_p^p\right)^{2/(p+2)}.
$$

## Controlled recovery test

Run from the repository root in MATLAB or GNU Octave.

```matlab
setup_SPLIT
test_SPLIT
r = check_SPLIT_claims(0:4);
```

The [designed demo](../demo.m) has four topics, four views, eight tasks and 100 relevant rows out of 200. All generated samples are used for estimating the factors. The test excludes the four bias rows and matches the four inferred topics to the true topics by maximizing the sum of absolute column cosines of W over all permutations. It reuses that assignment to measure the support of A, the largest B weight per topic and the largest absolute H loading per task. A tied or missing maximum counts as a miss. Row F1 measures recovery of the nonzero rows of Theta.

The table shows five-seed means from GNU Octave 9.4. The last column counts objective increases across all runs exceeding 1e−10 times the larger of one and the previous objective. The balanced check also asserts nonincrease without tolerance.

| Variant | Updates | A support F1 | Dominant view | Task topic | Active rows | Row F1 | Increases |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SPLIT1 | Classic | 0.8831 | 95% | 92.5% | 128.0 | 0.8737 | 28 |
| SPLIT1 | Balanced | 0.8894 | 95% | 100% | 126.8 | 0.8784 | 0 |
| SPLIT2 | Classic | 0.4000 | 95% | 92.5% | 200.0 | 0.6667 | 7 |
| SPLIT2 | Balanced | 0.3950 | 95% | 95% | 200.0 | 0.6667 | 0 |

## Prediction and interpretation

- **Original features.** [SPLIT_budget](TRADEOFF.md) first selects raw columns using a training-only ranking, then refits on those columns before comparing widths on validation data. [SPLIT_sparse](../SPLIT_sparse.m) applies a deployment limit to standardized input columns and separately checks native support counts. The limit concerns the number of retained columns. It cannot ensure that the selected set is the true support. Row normalization and Gaussian landmark maps in the [prediction pipeline](PREDICTION.md) can require all raw coordinates even when some mapped coefficients vanish.
- **Generalization.** [Prediction benchmarks](BENCHMARKS.md) and [tuning experiments](TUNING.md) use held-out examples. The grouped splits, search grid and calibration differ from the paper's per-task protocol. The repository reports new comparisons on Caltech101 and NUS-Object. It does not establish the original Table 3 win count across all four datasets.
- **Scope.** The recovery test addresses the designed example in Figs. 1–2. The sparsity crossover in Fig. 3, the best topic count in Fig. 4, the NUS-Scene ablation in Fig. 5 and the parameter sensitivity in Fig. 6 are dataset-specific observations. The equal-view ablation would require fixing B to ones. Setting lambda2 to zero is invalid in the factor solver.
