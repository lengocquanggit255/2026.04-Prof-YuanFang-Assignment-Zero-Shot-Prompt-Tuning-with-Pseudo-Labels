#!/usr/bin/env python
"""Post-run analysis for G2P2 pseudo-label prompt tuning results.

This entrypoint reads completed experiment outputs only. It does not load the
pretrained model and does not rerun prompt tuning.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import os
import re
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/g2p2_matplotlib_cache")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/g2p2_xdg_cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

try:
    from scipy import stats as scipy_stats
except Exception:  # pragma: no cover
    scipy_stats = None

from src.analyze_input_data import load_cora, load_splits


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--splits-dir", type=Path, default=Path("splits"))
    parser.add_argument("--baseline-results", type=Path, default=Path("outputs/results_by_task.csv"))
    parser.add_argument("--baseline-pseudo", type=Path, default=Path("outputs/pseudo_labels.csv"))
    parser.add_argument("--experiments-dir", type=Path, default=Path("analysis_outputs/experiments"))
    parser.add_argument("--output-dir", type=Path, default=Path("analysis_outputs/results_analysis"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--samples-per-class", type=int, default=200)
    parser.add_argument("--random-seed", type=int, default=2026)
    parser.add_argument("--run-pseudo-quality", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--run-task-diagnostics", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--run-significance", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--run-experiment-summaries", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--run-figures", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def parse_maybe_json(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except Exception:
        try:
            return ast.literal_eval(value)
        except Exception:
            return value


def write_dict_rows(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def sample_support_nodes(pseudo_ids: np.ndarray, class_id: int, samples_per_class: int, rng: np.random.Generator) -> np.ndarray:
    candidates = np.flatnonzero(pseudo_ids == class_id)
    if candidates.size <= samples_per_class:
        return candidates.astype(np.int64)
    return rng.choice(candidates, size=samples_per_class, replace=False).astype(np.int64)


def load_baseline(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], dict[int, dict[str, Any]]]:
    results = pd.read_csv(args.baseline_results)
    pseudo = pd.read_csv(args.baseline_pseudo, keep_default_na=False).sort_values("node_id")
    data = load_cora(args.data_dir)
    splits = load_splits(args.splits_dir, args.seeds)
    return results, pseudo, data, splits


def run_pseudo_quality(args: argparse.Namespace, pseudo: pd.DataFrame, data: dict[str, Any]) -> dict[str, Any]:
    output_dir = args.output_dir / "pseudo_quality"
    figures_dir = output_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    labeled = pseudo[pseudo["true_label"] != "nan"].copy()
    classnames = data["classnames"]
    y_true = labeled["true_label"].tolist()
    y_pred = labeled["pseudo_label"].tolist()
    precision, recall, macro_f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=classnames,
        average="macro",
        zero_division=0,
    )
    summary = {
        "num_nodes": int(len(pseudo)),
        "num_labeled_nodes": int(len(labeled)),
        "pseudo_label_accuracy_on_labeled": float(accuracy_score(y_true, y_pred)),
        "macro_precision_on_labeled": float(precision),
        "macro_recall_on_labeled": float(recall),
        "macro_f1_on_labeled": float(macro_f1),
        "mean_confidence_all_nodes": float(pseudo["confidence"].mean()),
        "mean_confidence_labeled_nodes": float(labeled["confidence"].mean()),
        "class_coverage": int(pseudo["pseudo_label"].nunique()),
        "missing_classes": json.dumps(sorted(set(classnames) - set(pseudo["pseudo_label"])), ensure_ascii=False),
    }
    pd.DataFrame([summary]).to_csv(output_dir / "summary.csv", index=False)

    rows: list[dict[str, Any]] = []
    for class_name in classnames:
        true_mask = labeled["true_label"] == class_name
        pred_mask = labeled["pseudo_label"] == class_name
        correct = int((true_mask & pred_mask).sum())
        pred_count = int(pred_mask.sum())
        true_count = int(true_mask.sum())
        rows.append(
            {
                "class_name": class_name,
                "true_labeled_count": true_count,
                "pseudo_labeled_count_all_nodes": int((pseudo["pseudo_label"] == class_name).sum()),
                "pseudo_labeled_count_labeled_nodes": pred_count,
                "correct_pseudo_count": correct,
                "pseudo_precision": correct / pred_count if pred_count else float("nan"),
                "pseudo_recall": correct / true_count if true_count else float("nan"),
            }
        )
    per_class = pd.DataFrame(rows)
    per_class.to_csv(output_dir / "per_class_quality.csv", index=False)

    import seaborn as sns

    top_counts = pseudo["pseudo_label"].value_counts().head(25).reset_index()
    top_counts.columns = ["pseudo_label", "count"]
    sns.set_theme(style="white", context="talk")
    fig, ax = plt.subplots(figsize=(12, 8))
    sns.barplot(data=top_counts, y="pseudo_label", x="count", ax=ax, color="#5BCFAE")
    ax.set_xlabel("Pseudo-labeled nodes", fontsize=18, fontweight="bold")
    ax.set_ylabel("")
    ax.tick_params(axis="both", labelsize=13)
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(figures_dir / "pseudo_label_counts_by_class_top25.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    return summary


def task_support_quality(
    results: pd.DataFrame,
    pseudo: pd.DataFrame,
    data: dict[str, Any],
    splits: dict[int, dict[str, Any]],
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    classnames = data["classnames"]
    true_labels = np.array(data["true_labels"], dtype=object)
    pseudo_ids = pseudo["pseudo_label_id"].to_numpy(dtype=np.int64)
    confidence = pseudo["confidence"].to_numpy(dtype=float)
    task_rows: list[dict[str, Any]] = []
    class_rows: list[dict[str, Any]] = []

    for _, result in results.iterrows():
        seed = int(result["seed"])
        task_id = int(result["task_id"])
        task_class_ids = list(map(int, splits[seed]["task_list"][task_id]))
        task_class_names = [classnames[class_id] for class_id in task_class_ids]
        rng = np.random.default_rng(args.random_seed + seed * 1000 + task_id)
        support_ids: list[int] = []
        support_pred_ids: list[int] = []
        sample_counts: list[int] = []
        available_counts: list[int] = []
        class_precisions: list[float] = []

        for class_id in task_class_ids:
            selected = sample_support_nodes(pseudo_ids, class_id, args.samples_per_class, rng)
            support_ids.extend(selected.tolist())
            support_pred_ids.extend([class_id] * len(selected))
            sample_counts.append(int(len(selected)))
            available_counts.append(int((pseudo_ids == class_id).sum()))
            labels = true_labels[selected]
            labeled_mask = labels != "nan"
            labeled_count = int(labeled_mask.sum())
            correct = int((labels[labeled_mask] == classnames[class_id]).sum()) if labeled_count else 0
            precision = correct / labeled_count if labeled_count else float("nan")
            class_precisions.append(precision)
            class_rows.append(
                {
                    "seed": seed,
                    "task_id": task_id,
                    "class_id": class_id,
                    "class_name": classnames[class_id],
                    "available_pseudo_nodes": int((pseudo_ids == class_id).sum()),
                    "sampled_support_nodes": int(len(selected)),
                    "labeled_support_nodes": labeled_count,
                    "correct_pseudo_on_labeled_support": correct,
                    "precision_on_labeled_support": precision,
                    "mean_confidence_support": float(np.mean(confidence[selected])) if len(selected) else float("nan"),
                }
            )

        support_ids_np = np.array(support_ids, dtype=np.int64)
        support_pred_ids_np = np.array(support_pred_ids, dtype=np.int64)
        labels = true_labels[support_ids_np]
        labeled_mask = labels != "nan"
        y_true = labels[labeled_mask]
        y_pred = np.array([classnames[i] for i in support_pred_ids_np[labeled_mask]], dtype=object)
        correct_mask = y_true == y_pred
        in_task_mask = np.isin(y_true, task_class_names)
        mean_sample_count = float(np.mean(sample_counts)) if sample_counts else float("nan")
        cv = float(np.std(sample_counts) / mean_sample_count) if mean_sample_count else float("nan")
        task_rows.append(
            {
                "seed": seed,
                "task_id": task_id,
                "zero_shot_accuracy": float(result["zero_shot_accuracy"]),
                "tuned_accuracy": float(result["test_accuracy"]),
                "accuracy_delta": float(result["test_accuracy"]) - float(result["zero_shot_accuracy"]),
                "zero_shot_macro_f1": float(result["zero_shot_macro_f1"]),
                "tuned_macro_f1": float(result["test_macro_f1"]),
                "macro_f1_delta": float(result["test_macro_f1"]) - float(result["zero_shot_macro_f1"]),
                "support_size": int(len(support_ids_np)),
                "labeled_support_nodes": int(labeled_mask.sum()),
                "pseudo_support_accuracy_on_labeled": float(correct_mask.mean()) if len(correct_mask) else float("nan"),
                "pseudo_support_macro_f1_over_task_labels": float(
                    f1_score(y_true, y_pred, labels=task_class_names, average="macro", zero_division=0)
                )
                if len(y_true)
                else float("nan"),
                "true_label_in_task_rate": float(in_task_mask.mean()) if len(in_task_mask) else float("nan"),
                "mean_confidence_support": float(np.mean(confidence[support_ids_np])) if len(support_ids_np) else float("nan"),
                "mean_class_precision_on_labeled_support": float(np.nanmean(class_precisions)),
                "min_class_precision_on_labeled_support": float(np.nanmin(class_precisions)),
                "min_sample_count": int(np.min(sample_counts)) if sample_counts else 0,
                "median_sample_count": float(np.median(sample_counts)) if sample_counts else float("nan"),
                "sample_count_cv": cv,
                "classes_below_200": int(sum(count < args.samples_per_class for count in sample_counts)),
                "min_available_count": int(np.min(available_counts)) if available_counts else 0,
                "task_classes": json.dumps(task_class_names, ensure_ascii=False),
            }
        )
    return pd.DataFrame(task_rows), pd.DataFrame(class_rows)


def run_task_diagnostics(
    args: argparse.Namespace,
    results: pd.DataFrame,
    pseudo: pd.DataFrame,
    data: dict[str, Any],
    splits: dict[int, dict[str, Any]],
) -> pd.DataFrame:
    output_dir = args.output_dir / "task_diagnostics"
    output_dir.mkdir(parents=True, exist_ok=True)
    task_df, class_df = task_support_quality(results, pseudo, data, splits, args)
    task_df.to_csv(output_dir / "task_pseudo_support_quality.csv", index=False)
    class_df.to_csv(output_dir / "task_pseudo_support_quality_by_class.csv", index=False)
    corr_cols = [
        "accuracy_delta",
        "macro_f1_delta",
        "pseudo_support_accuracy_on_labeled",
        "pseudo_support_macro_f1_over_task_labels",
        "sample_count_cv",
        "min_sample_count",
        "support_size",
        "mean_confidence_support",
        "true_label_in_task_rate",
    ]
    task_df[corr_cols].corr(numeric_only=True).to_csv(output_dir / "task_delta_correlations.csv")
    return task_df


def paired_test(values_a: np.ndarray, values_b: np.ndarray) -> dict[str, Any]:
    diff = values_b - values_a
    row = {
        "n": int(len(diff)),
        "mean_difference": float(np.mean(diff)),
        "std_difference": float(np.std(diff, ddof=1)),
        "wins": int(np.sum(diff > 0)),
        "losses": int(np.sum(diff < 0)),
        "ties": int(np.sum(diff == 0)),
    }
    if scipy_stats is not None:
        t_stat, t_p = scipy_stats.ttest_rel(values_b, values_a)
        row["paired_t_statistic"] = float(t_stat)
        row["paired_t_pvalue"] = float(t_p)
        try:
            w_stat, w_p = scipy_stats.wilcoxon(diff)
            row["wilcoxon_statistic"] = float(w_stat)
            row["wilcoxon_pvalue"] = float(w_p)
        except ValueError:
            row["wilcoxon_statistic"] = float("nan")
            row["wilcoxon_pvalue"] = float("nan")
    return row


def run_significance(args: argparse.Namespace, results: pd.DataFrame) -> list[dict[str, Any]]:
    output_dir = args.output_dir / "significance"
    figures_dir = output_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    baseline = paired_test(results["zero_shot_accuracy"].to_numpy(float), results["test_accuracy"].to_numpy(float))
    baseline["comparison"] = "zero_shot_vs_baseline_tuned"
    rows.append(baseline)

    lr001_candidates = [
        args.experiments_dir / "sensitivity" / "prompt_lr_0_001" / "results_by_task.csv",
        Path("analysis_outputs/sensitivity/prompt_lr_0_001/results_by_task.csv"),
    ]
    for path in lr001_candidates:
        if path.exists():
            lr001 = pd.read_csv(path)
            lr_row = paired_test(results["zero_shot_accuracy"].to_numpy(float), lr001["test_accuracy"].to_numpy(float))
            lr_row["comparison"] = "zero_shot_vs_prompt_lr_0_001_tuned"
            rows.append(lr_row)
            break

    write_dict_rows(output_dir / "paired_tests.csv", rows)
    diff_df = pd.DataFrame(
        {
            "seed": results["seed"],
            "task_id": results["task_id"],
            "baseline_tuned_minus_zero": results["test_accuracy"] - results["zero_shot_accuracy"],
        }
    )
    diff_df.to_csv(output_dir / "paired_differences.csv", index=False)

    import seaborn as sns

    sns.set_theme(style="white", context="talk")
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(100.0 * diff_df["baseline_tuned_minus_zero"], bins=20, color="#77C0FD", ax=ax)
    ax.set_xlabel("Tuned - zero-shot accuracy (pp)", fontsize=18, fontweight="bold")
    ax.set_ylabel("Task count", fontsize=18, fontweight="bold")
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(figures_dir / "paired_difference_histogram.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    return rows


def read_summary_csv_candidates(candidates: list[Path]) -> pd.DataFrame | None:
    for path in candidates:
        if path.exists():
            return pd.read_csv(path)
    return None


def save_line_figure(path: Path, df: pd.DataFrame, x: str, y: str, xlabel: str, color: str, log_x: bool = False) -> None:
    import seaborn as sns

    path.parent.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="white", context="talk")
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.lineplot(data=df, x=x, y=y, marker="o", markersize=12, linewidth=3.5, color=color, ax=ax)
    if "std" in df.columns:
        ax.errorbar(df[x], df[y], yerr=df["std"], fmt="none", ecolor=color, elinewidth=2.5, capsize=7, alpha=0.85)
    if log_x:
        ax.set_xscale("log")
        ax.set_xticks(df[x].tolist())
        ax.set_xticklabels([f"{value:g}" for value in df[x].tolist()])
    else:
        ax.set_xticks(df[x].tolist())
    ax.set_xlabel(xlabel, fontsize=20, fontweight="bold")
    ax.set_ylabel("Pseudo-tuned Accuracy (%)", fontsize=20, fontweight="bold")
    ax.tick_params(axis="both", labelsize=16)
    ax.grid(False)
    for _, row in df.iterrows():
        ax.annotate(f"{row[y]:.2f}", (row[x], row[y]), textcoords="offset points", xytext=(0, 12), ha="center", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def run_experiment_summaries(args: argparse.Namespace) -> None:
    output_dir = args.output_dir / "experiment_summaries"
    figures_dir = output_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    prompt_summary = read_summary_csv_candidates(
        [
            args.experiments_dir / "prompt_sweep" / "prompt_sweep_summary.csv",
            Path("analysis_outputs/prompt_sweep_summary.csv"),
        ]
    )
    if prompt_summary is not None:
        prompt_summary.to_csv(output_dir / "prompt_sweep_summary.csv", index=False)

    sensitivity = read_summary_csv_candidates(
        [
            args.experiments_dir / "sensitivity" / "sensitivity_summary.csv",
            Path("analysis_outputs/sensitivity_summary.csv"),
        ]
    )
    if sensitivity is not None:
        sensitivity.to_csv(output_dir / "sensitivity_summary.csv", index=False)
        sens = sensitivity.copy()
        sens["accuracy_pct"] = 100.0 * sens["pseudo_tuned_accuracy_mean"].astype(float)
        sens["std"] = 100.0 * sens["pseudo_tuned_accuracy_std"].astype(float)
        for param, xlabel, color, log_x in [
            ("prompt_lr", "Prompt Learning Rate", "#77C0FD", True),
            ("coop_n_ctx", "Number of context tokens", "#F34D37", False),
            ("samples_per_class", "Samples per class", "#5BCFAE", False),
            ("neigh_num", "Number of neighbors per Support Node", "#F34D37", False),
        ]:
            rows = sens[(sens["varied_param"] == param) | (sens["config_id"] == "baseline")].copy()
            if len(rows) >= 2:
                rows[param] = rows[param].astype(float)
                rows = rows.sort_values(param)
                save_line_figure(figures_dir / f"{param}_accuracy_line.png", rows, param, "accuracy_pct", xlabel, color, log_x=log_x)


def run_task_gain_heatmaps(args: argparse.Namespace, results: pd.DataFrame) -> None:
    import seaborn as sns
    from matplotlib.colors import LinearSegmentedColormap

    figures_dir = args.output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    seeds = sorted(results["seed"].astype(int).unique())
    task_ids = sorted(results["task_id"].astype(int).unique())
    acc = np.full((len(seeds), len(task_ids)), np.nan)
    f1 = np.full_like(acc, np.nan)
    seed_to_row = {seed: idx for idx, seed in enumerate(seeds)}
    task_to_col = {task: idx for idx, task in enumerate(task_ids)}
    for _, row in results.iterrows():
        r = seed_to_row[int(row["seed"])]
        c = task_to_col[int(row["task_id"])]
        acc[r, c] = 100.0 * (float(row["test_accuracy"]) - float(row["zero_shot_accuracy"]))
        f1[r, c] = 100.0 * (float(row["test_macro_f1"]) - float(row["zero_shot_macro_f1"]))

    def save(matrix: np.ndarray, color: str, filename: str) -> None:
        vmax = float(np.nanmax(np.abs(matrix)))
        cmap = LinearSegmentedColormap.from_list(filename, ["#ffffff", color])
        sns.set_theme(style="white", context="talk")
        fig, ax = plt.subplots(figsize=(18, 7))
        sns.heatmap(
            matrix,
            ax=ax,
            cmap=cmap,
            center=0,
            vmin=-vmax,
            vmax=vmax,
            annot=True,
            fmt=".1f",
            annot_kws={"fontsize": 13, "fontweight": "bold"},
            cbar_kws={"label": "Gain (percentage points)"},
            xticklabels=task_ids,
            yticklabels=seeds,
        )
        ax.set_xlabel("Task ID", fontsize=22, fontweight="bold")
        ax.set_ylabel("Seed", fontsize=22, fontweight="bold")
        ax.tick_params(axis="both", labelsize=16)
        fig.tight_layout()
        fig.savefig(figures_dir / f"{filename}.png", dpi=220, bbox_inches="tight")
        plt.close(fig)

    save(acc, "#F34D37", "task_accuracy_gain_heatmap")
    save(f1, "#77C0FD", "task_macro_f1_gain_heatmap")


def replot_representative_curves(args: argparse.Namespace) -> None:
    curve_dirs = [
        args.experiments_dir / "representative_curves",
        Path("analysis_outputs/representative_curves"),
    ]
    source_dir = next((path for path in curve_dirs if path.exists()), None)
    if source_dir is None:
        return
    figures_dir = args.output_dir / "representative_curves" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    import seaborn as sns

    for csv_path in sorted(source_dir.glob("curve_*.csv")):
        rows = pd.read_csv(csv_path)
        match = re.search(r"_seed(\d+)_task(\d+)\.csv$", csv_path.name)
        if not match:
            continue
        sns.set_theme(style="white", context="talk")
        fig, ax1 = plt.subplots(figsize=(11, 6))
        sns.lineplot(data=rows, x="epoch", y="loss", ax=ax1, color="#77C0FD", linewidth=3.0, label="Pseudo-train loss")
        ax1.set_xlabel("Epoch", fontsize=20, fontweight="bold")
        ax1.set_ylabel("Loss", color="#77C0FD", fontsize=20, fontweight="bold")
        ax1.tick_params(axis="y", labelcolor="#77C0FD", labelsize=16)
        ax1.tick_params(axis="x", labelsize=16)
        ax1.grid(False)
        ax2 = ax1.twinx()
        sns.lineplot(data=rows, x="epoch", y="pseudo_train_acc", ax=ax2, color="#F34D37", linewidth=3.0, label="Pseudo-train acc")
        if "val_accuracy" in rows.columns:
            sns.lineplot(data=rows, x="epoch", y="val_accuracy", ax=ax2, color="#5BCFAE", linewidth=3.0, linestyle="--", label="Val acc")
        ax2.set_ylabel("Accuracy", color="#F34D37", fontsize=20, fontweight="bold")
        ax2.tick_params(axis="y", labelcolor="#F34D37", labelsize=16)
        ax2.set_ylim(0.0, 1.02)
        ax2.grid(False)
        lines_1, labels_1 = ax1.get_legend_handles_labels()
        lines_2, labels_2 = ax2.get_legend_handles_labels()
        if ax1.get_legend() is not None:
            ax1.get_legend().remove()
        if ax2.get_legend() is not None:
            ax2.get_legend().remove()
        ax2.legend(lines_1 + lines_2, labels_1 + labels_2, loc="best", fontsize=16, frameon=True)
        fig.tight_layout()
        fig.savefig(figures_dir / f"{csv_path.stem}.png", dpi=220, bbox_inches="tight")
        plt.close(fig)


def write_analysis_summary(args: argparse.Namespace, pieces: dict[str, Any]) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "analysis_summary.json").write_text(json.dumps(pieces, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results, pseudo, data, splits = load_baseline(args)
    summary: dict[str, Any] = {}
    if args.run_pseudo_quality:
        summary["pseudo_quality"] = run_pseudo_quality(args, pseudo, data)
    task_df = None
    if args.run_task_diagnostics:
        task_df = run_task_diagnostics(args, results, pseudo, data, splits)
        summary["task_diagnostics"] = {
            "num_tasks": int(len(task_df)),
            "mean_accuracy_delta": float(task_df["accuracy_delta"].mean()),
            "mean_pseudo_support_accuracy": float(task_df["pseudo_support_accuracy_on_labeled"].mean()),
        }
    if args.run_significance:
        summary["significance"] = run_significance(args, results)
    if args.run_experiment_summaries:
        run_experiment_summaries(args)
    if args.run_figures:
        run_task_gain_heatmaps(args, results)
        replot_representative_curves(args)
    write_analysis_summary(args, summary)
    print(args.output_dir / "analysis_summary.json")


if __name__ == "__main__":
    main()
