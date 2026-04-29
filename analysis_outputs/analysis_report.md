# Prompt Template Analysis

This report contains EDA, prompt-template sweep, and one-at-a-time model-parameter sensitivity.

Baseline tuning parameters:

| Parameter | Value |
| --- | --- |
| Seeds | `[1, 2, 4, 8, 16]` |
| Samples per class | `200` |
| Epochs | `50` |
| Prompt lr | `0.01` |
| CoOp context tokens | `4` |
| Neighbor texts | `3` |

## EDA


| Metric | Value |
| --- | ---: |
| Nodes | 25120 |
| Labeled nodes | 17093 |
| Classes | 70 |
| Undirected edge-index entries | 182280 |
| Mean text length | 141.26 |
| P95 text length | 277.00 |
| Mean degree | 7.26 |
| P95 degree | 21.00 |
| Pseudo-label accuracy on labeled nodes | 21.36% |
| Mean pseudo confidence | 0.822 |
| Mean task tuned-zero delta | -0.52% |
| Tasks improved after tuning | 38 |
| Tasks degraded after tuning | 27 |


EDA files:

- `eda/true_label_distribution.csv`
- `eda/pseudo_label_distribution.csv`
- `eda/pseudo_confusion_matrix.csv`
- `eda/task_diagnostics.csv`
- `eda/task_delta_correlations.csv`
- `eda/figures/`

## Prompt Sweep

| Prompt id | Template | Zero-shot acc (%) | Pseudo-tuned acc (%) | Tuned - zero (%) | Pseudo classes | Mean confidence |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| label_only | `[ClassName]` | 63.52 | 64.05 | +0.53 | 69 | 0.831 |
| a | `a ` | 65.27 | 64.75 | -0.52 | 69 | 0.822 |
| an | `an ` | 64.62 | 63.88 | -0.74 | 68 | 0.806 |
| of | `of ` | 64.82 | 64.51 | -0.30 | 69 | 0.818 |
| paper_of | `paper of ` | 62.48 | 62.71 | +0.23 | 68 | 0.817 |
| research_of | `research of ` | 61.96 | 62.80 | +0.84 | 69 | 0.814 |
| a_paper_of | `a paper of ` | 61.87 | 61.45 | -0.41 | 69 | 0.835 |
| a_research_of | `a research of ` | 60.92 | 62.42 | +1.50 | 68 | 0.810 |
| a_model_of | `a model of ` | 60.93 | 60.21 | -0.72 | 69 | 0.832 |
| research_paper_of | `research paper of ` | 61.09 | 62.36 | +1.27 | 68 | 0.805 |
| a_research_paper_of | `a research paper of ` | 60.85 | 61.52 | +0.67 | 69 | 0.829 |

Best zero-shot prompt: `a` with `a `, accuracy `65.27%`.

Best pseudo-tuned prompt: `a` with `a `, accuracy `64.75%`.

Lowest pseudo-label class coverage: `an` covers `68` out of 70 classes.

Prompt figures:

- `figures/prompt_sweep_accuracy.png`
- `figures/prompt_sweep_class_coverage.png`

## Sensitivity Grid

One-at-a-time sensitivity keeps all other parameters at baseline.

| Config | Varied param | Value | Pseudo-tuned acc (%) | Delta vs baseline (%) |
| --- | --- | ---: | ---: | ---: |
| baseline | baseline | `baseline` | 64.75 | +0.00 |
| prompt_lr_0_0005 | prompt_lr | `0.0005` | 65.46 | +0.70 |
| prompt_lr_0_001 | prompt_lr | `0.001` | 65.36 | +0.61 |
| prompt_lr_0_002 | prompt_lr | `0.002` | 65.41 | +0.65 |
| prompt_lr_0_005 | prompt_lr | `0.005` | 64.94 | +0.19 |
| epochs_10 | epochs | `10` | 64.69 | -0.06 |
| epochs_30 | epochs | `30` | 64.85 | +0.10 |
| samples_per_class_50 | samples_per_class | `50` | 65.17 | +0.42 |
| samples_per_class_100 | samples_per_class | `100` | 64.92 | +0.17 |
| coop_n_ctx_2 | coop_n_ctx | `2` | 65.15 | +0.40 |
| coop_n_ctx_8 | coop_n_ctx | `8` | 65.28 | +0.53 |
| neigh_num_1 | neigh_num | `1` | 65.03 | +0.28 |
| neigh_num_5 | neigh_num | `5` | 64.91 | +0.15 |

Baseline sensitivity accuracy is `64.75%`. Best sensitivity config is `prompt_lr_0_0005` with `65.46%`.

Sensitivity figures:

- `figures/sensitivity_accuracy.png`
- `figures/sensitivity_delta_vs_baseline.png`


## Representative Training Curves

The selected tasks cover strong improvement, mild improvement, mild decline, and strong decline under the baseline setting. Curves log pseudo-train loss, pseudo-train accuracy, and validation accuracy by epoch. Early stopping uses validation accuracy with patience `10`; test labels are used only once for final evaluation.

| Category | Seed | Task | Zero-shot acc (%) | Baseline tuned acc (%) | Early-stop tuned acc (%) | Baseline delta (%) | Epochs ran | Best epoch | Best val acc (%) | Figure |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| strong_improve | 1 | 3 | 61.67 | 74.64 | 81.92 | +12.98 | 17 | 7 | 88.00 | `analysis_outputs/representative_curves/figures/curve_strong_improve_seed1_task3.png` |
| mild_improve | 8 | 1 | 69.22 | 69.49 | 73.34 | +0.27 | 12 | 2 | 76.00 | `analysis_outputs/representative_curves/figures/curve_mild_improve_seed8_task1.png` |
| mild_decline | 1 | 7 | 58.35 | 58.04 | 67.63 | -0.31 | 12 | 2 | 76.00 | `analysis_outputs/representative_curves/figures/curve_mild_decline_seed1_task7.png` |
| strong_decline | 4 | 10 | 48.19 | 31.21 | 36.32 | -16.98 | 15 | 5 | 72.00 | `analysis_outputs/representative_curves/figures/curve_strong_decline_seed4_task10.png` |

Files:

- `representative_curves/selected_tasks.csv`
- `representative_curves/curve_<category>_seed*_task*.csv`
- `representative_curves/figures/`



## Pseudo-label Quality

| Metric | Value |
| --- | ---: |
| Labeled nodes evaluated | 17093 |
| Pseudo-label accuracy on labeled nodes | 21.36% |
| Macro precision | 17.29% |
| Macro recall | 18.67% |
| Macro F1 | 14.44% |
| Mean confidence, all nodes | 0.822 |
| Mean confidence, labeled nodes | 0.821 |
| Pseudo-label class coverage | 69 / 70 |
| Missing pseudo-label classes | 1 |

Files:

- `pseudo_quality/summary.csv`
- `pseudo_quality/per_class_quality.csv`
- `pseudo_quality/figures/pseudo_label_counts_by_class_top25.png`



## Paired Significance

Task-level paired tests compare accuracy on the same 65 tasks.

| Comparison | Tasks | Zero-shot mean (%) | Tuned mean (%) | Mean diff (%) | W/L/T | Paired t p | Wilcoxon p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| zero_vs_baseline_tuned | 65 | 65.27 | 64.75 | -0.52 | 38/27/0 | 0.5131 | 0.7022 |
| zero_vs_lr001_tuned | 65 | 65.27 | 65.36 | +0.09 | 38/27/0 | 0.903 | 0.4196 |

- `zero_vs_baseline_tuned` is not statistically significant by Wilcoxon at alpha 0.05.
- `zero_vs_lr001_tuned` is not statistically significant by Wilcoxon at alpha 0.05.

Files:

- `significance/paired_tests.csv`
- `significance/paired_differences.csv`
- `significance/figures/paired_difference_histogram.png`




## Interpretation

The prompt template affects the pseudo labels before prompt tuning. A prompt can improve zero-shot accuracy but still produce noisy support sets for prompt tuning. Use `prompt_sweep_summary.csv` to compare prompt-level means and inspect each `prompt_sweep/<prompt_id>/pseudo_labels.csv` when a prompt has low class coverage or unusually high confidence.

For model parameters, use `sensitivity_summary.csv` for the compact view and each `sensitivity/<config_id>/results_by_task.csv` for task-level behavior.
