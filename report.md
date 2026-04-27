# G2P2 Zero-Shot Pseudo-Label Prompt Tuning

## Method

This experiment extends G2P2 by using zero-shot predictions as pseudo labels, then using those pseudo-labeled nodes as the support set for continuous prompt tuning.

```text
Load Cora graph, node features, class names, and five provided splits.
Load the pretrained G2P2 CLIP model.
Encode prompts: "a " + class_name for all 70 Cora classes.
Precompute frozen node embeddings with the pretrained GNN.
Assign each node the class with maximum cosine similarity to the prompt embedding.
For each split and task:
  For each task class, sample up to 200 nodes with that pseudo label.
  Initialize CoOp continuous prompt vectors from sampled node texts and graph-neighbor texts.
  Freeze G2P2 encoders and optimize only prompt vectors for 50 epochs.
  Evaluate the learned prompt on the task test nodes using true labels only for metrics.
Report per-split means and final mean +/- std across five splits.
```

## Hyperparameters

| Parameter | Value |
| --- | --- |
| Pseudo-label prompt | `a [ClassName]` |
| Samples per class | 200 |
| Prompt tokens | 4 |
| Prompt learning rate used | 0.01 |
| Epochs | 50 |
| Neighbor texts per support node | 3 |
| Context length | 128 |
| Trial learning rates | [0.001, 0.01] |
| Trial epochs | 10 |

Trial details are from seed `1` when available; full results use the configured G2P2 paper setting `prompt_lr=0.01`.

| Trial lr | Trial tasks | Mean pseudo loss | Mean pseudo acc (%) | Mean eval acc (%) |
| ---: | ---: | ---: | ---: | ---: |
| 0.001 | 3 | 0.1188 | 97.41 | 61.40 |
| 0.01 | 3 | 0.1521 | 96.38 | 63.57 |

## Results

Scores below are percentages. CSV and JSON outputs store the same metrics as fractions.

| Seed | Tasks | Zero-shot acc (%) | Pseudo-label tuned acc (%) |
| --- | ---: | ---: | ---: |
| 1 | 13 | 65.57 | 65.66 |
| 2 | 13 | 71.31 | 71.83 |
| 4 | 13 | 62.40 | 61.83 |
| 8 | 13 | 63.74 | 61.90 |
| 16 | 13 | 63.36 | 62.55 |

Final zero-shot accuracy: **65.27 +/- 3.19**

Final pseudo-label prompt tuning accuracy: **64.75 +/- 3.80**

The assignment baselines for Cora are G2P2 `63.52 +/- 2.89` and G2P2+d `65.28 +/- 3.12`.

## Training Curves

The figures plot pseudo-label training loss and pseudo-label support accuracy. True test labels are not used for prompt optimization.

- `outputs/figures/training_curve_seed1_task0.png`
- `outputs/figures/training_curve_seed2_task0.png`
- `outputs/figures/training_curve_seed4_task0.png`
- `outputs/figures/training_curve_seed8_task0.png`
- `outputs/figures/training_curve_seed16_task0.png`

## Interpretation

The pseudo-label step transfers the zero-shot G2P2 class ranking into a synthetic support set. Prompt tuning then adapts only the continuous prompt vectors for each downstream task while the pretrained graph and text encoders stay frozen. Classes with fewer than 200 pseudo-labeled nodes use all available pseudo-labeled nodes, and this count is recorded in `outputs/results_by_task.csv`.

In this CPU run, pseudo-label prompt tuning averaged 64.75%, slightly below the same-run zero-shot baseline of 65.27%. The task-level CSV shows that tuning helps some class combinations but hurts others, which is consistent with noisy pseudo labels being reinforced by prompt optimization when no true support labels are used.
