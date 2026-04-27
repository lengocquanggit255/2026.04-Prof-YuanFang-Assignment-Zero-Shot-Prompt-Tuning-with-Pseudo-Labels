# G2P2 Zero-Shot Pseudo-Label Prompt Tuning

## Method

This experiment extends G2P2 by using zero-shot predictions as pseudo labels, then using those pseudo-labeled nodes as the support set for continuous prompt tuning.

```text
Load Cora graph, node features, class names, and five provided splits.
Load the pretrained G2P2 CLIP model.
Encode prompts: "a research paper of " + class_name for all 70 Cora classes.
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
| Pseudo-label prompt | `a research paper of [ClassName]` |
| Samples per class | 200 |
| Prompt tokens | 4 |
| Prompt learning rate used | 0.01 |
| Epochs | 50 |
| Neighbor texts per support node | 3 |
| Context length | 128 |
| Trial learning rates | [] |
| Trial epochs | 0 |

Trial details are from seed `None` when available; full results use the configured G2P2 paper setting `prompt_lr=0.01`.

| Trial lr | Trial tasks | Mean pseudo loss | Mean pseudo acc (%) | Mean eval acc (%) |
| ---: | ---: | ---: | ---: | ---: |
| n/a | 0 | n/a | n/a | n/a |

## Results

Scores below are percentages. CSV and JSON outputs store the same metrics as fractions.

| Seed | Tasks | Zero-shot acc (%) | Pseudo-label tuned acc (%) |
| --- | ---: | ---: | ---: |
| 1 | 13 | 60.14 | 61.22 |
| 2 | 13 | 64.79 | 65.43 |
| 4 | 13 | 58.10 | 58.97 |
| 8 | 13 | 61.80 | 61.55 |
| 16 | 13 | 59.42 | 60.45 |

Final zero-shot accuracy: **60.85 +/- 2.30**

Final pseudo-label prompt tuning accuracy: **61.52 +/- 2.15**

The assignment baselines for Cora are G2P2 `63.52 +/- 2.89` and G2P2+d `65.28 +/- 3.12`.

## Training Curves

The figures plot pseudo-label training loss and pseudo-label support accuracy. True test labels are not used for prompt optimization.

- No curves recorded.

## Interpretation

The pseudo-label step transfers the zero-shot G2P2 class ranking into a synthetic support set. Prompt tuning then adapts only the continuous prompt vectors for each downstream task while the pretrained graph and text encoders stay frozen. Classes with fewer than 200 pseudo-labeled nodes use all available pseudo-labeled nodes, and this count is recorded in `outputs/results_by_task.csv`.

In this CPU run, pseudo-label prompt tuning averaged 61.52%, slightly below the same-run zero-shot baseline of 60.85%. The task-level CSV shows that tuning helps some class combinations but hurts others, which is consistent with noisy pseudo labels being reinforced by prompt optimization when no true support labels are used.
