# Appendix D. Statistical Methods and Results

## D.1 Outcome definitions

- **ROC-AUC:** ranking discrimination; threshold-independent.
- **Average Precision (AP):** non-interpolated stepwise precision–recall summary used as the project PR-AUC convention.
- **Fixed-threshold classification:** probability `>=0.5` is positive; confusion order is TN, FP, FN, TP.
- **Calibration:** ten equal-width probability bins for ECE/MCE and reliability; Brier and log loss are separate probabilistic scoring measures.
- **Stage 10 high-confidence wrong-class record:** one model-image observation where the incorrect class probability is at least 0.90. This is a model-image count, not a unique image or patient count.

## D.2 Validation protocol

The Stage 11 validation plan compared three architecture pairs separately for each flip condition. Paired DeLong tests compared ROC-AUC; two-sided exact McNemar tests compared binary correctness at 0.5. Each test family used six pairwise comparisons and Bonferroni alpha `0.05/6 = 0.008333…`. The plan describes two-sided DeLong normal approximation with half-credit tie handling and explicit degenerate-variance status. Bootstrap used 2,000 paired image resamples, seed 42, percentile 95% intervals with linear interpolation; a shared index draw preserves pair matching. One-class draws were counted and excluded only for undefined AUC/AP interval calculations.

The original comparison and bootstrap tables are copied in [validation_statistical_comparisons.csv](../tables/validation_statistical_comparisons.csv) and [validation_bootstrap_results.csv](../tables/validation_bootstrap_results.csv). The archived summary states no comparison passed correction and all 12 paired ROC-AUC/accuracy difference intervals included zero. This statement remains exploratory because validation selected checkpoints.

## D.3 Stage 13 protocol and output tables

Stage 13 used the same six pairwise architecture comparisons within flip conditions, on 1,114 paired test-image predictions, at threshold 0.5. Its 2,000 bootstrap resamples use seed 42 and percentile intervals with linear interpolation. Log-loss probability clipping is `1e-15`. No flip-factor inferential test was run.

The copies of original machine-readable outputs are:

| Output | Report copy |
|---|---|
| Model-wise intervals | [stage13_model_bootstrap_intervals.csv](../tables/stage13_model_bootstrap_intervals.csv) |
| Paired ROC-AUC and accuracy differences | [stage13_paired_bootstrap_differences.csv](../tables/stage13_paired_bootstrap_differences.csv) |
| DeLong test rows | [stage13_paired_delong.csv](../tables/stage13_paired_delong.csv) |
| McNemar test rows | [stage13_exact_mcnemar.csv](../tables/stage13_exact_mcnemar.csv) |

Two paired DeLong comparisons for ResNet18 versus MobileNetV2 passed Bonferroni correction: no-flip raw p=0.006808760, adjusted p=0.040852562; flip raw p=0.000273172, adjusted p=0.001639033. The per-comparison raw-p cutoff is `0.05/6 = 0.008333…`, equivalently the adjusted-p cutoff is 0.05. The other four adjusted DeLong comparisons did not pass. None of the six McNemar comparisons passed; the smallest reported adjusted p-value is 0.061864242. These are image-level comparisons, and patient clustering is not modeled.

## D.4 Interpretation

Bootstrap intervals are descriptive image-resampling uncertainty intervals; they are not multiplicity-corrected and do not remove checkpoint-selection bias, patient clustering, or single-seed limitations. DeLong significance does not establish clinical importance. McNemar non-significance does not demonstrate equivalence. ECE values are bin-dependent. No result should be described as patient-level inference.
