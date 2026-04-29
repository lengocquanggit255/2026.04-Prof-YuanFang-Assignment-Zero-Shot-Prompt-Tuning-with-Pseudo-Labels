#!/usr/bin/env python
"""Prompt-template analysis for the G2P2 pseudo-label assignment."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/g2p2_matplotlib_cache")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/g2p2_xdg_cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import precision_recall_fscore_support

try:
    from scipy import stats as scipy_stats
except Exception:  # pragma: no cover - fallback for minimal environments
    scipy_stats = None

import run_pseudo_label_prompt_tuning as runner


PROMPT_TEMPLATES: dict[str, str] = {
    "label_only": "",
    "a": "a ",
    "an": "an ",
    "of": "of ",
    "paper_of": "paper of ",
    "research_of": "research of ",
    "a_paper_of": "a paper of ",
    "a_research_of": "a research of ",
    "a_model_of": "a model of ",
    "research_paper_of": "research paper of ",
    "a_research_paper_of": "a research paper of ",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--model-path", type=Path, default=Path("model/node_ttgt_8&12_0.1.pkl"))
    parser.add_argument("--splits-dir", type=Path, default=Path("splits"))
    parser.add_argument("--g2p2-dir", type=Path, default=Path("G2P2"))
    parser.add_argument("--output-dir", type=Path, default=Path("analysis_outputs"))
    parser.add_argument("--baseline-results", type=Path, default=Path("outputs/results_by_task.csv"))
    parser.add_argument("--baseline-pseudo", type=Path, default=Path("outputs/pseudo_labels.csv"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--prompt-ids", nargs="+", default=list(PROMPT_TEMPLATES))
    parser.add_argument("--samples-per-class", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--prompt-lr", type=float, default=0.01)
    parser.add_argument("--coop-n-ctx", type=int, default=4)
    parser.add_argument("--neigh-num", type=int, default=3)
    parser.add_argument("--context-length", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--random-seed", type=int, default=2026)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--num-threads", type=int, default=0)
    parser.add_argument("--early-stopping-patience", type=int, default=0)
    parser.add_argument("--max-tasks-per-seed", type=int, default=None)
    parser.add_argument("--figure-tasks-per-seed", type=int, default=0)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--run-eda", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--run-prompt-sweep", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--run-sensitivity", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--run-representative-curves", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--run-pseudo-quality", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--run-significance", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--run-top-prompt-lr001", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--run-task-gain-heatmaps", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--run-coop-n-ctx-figure", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--run-samples-per-class-figure", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--run-neigh-num-figure", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--run-prompt-lr-figure", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--curve-source-results", type=Path, default=Path("outputs/results_by_task.csv"))
    parser.add_argument("--curve-prompt", type=str, default="a ")
    parser.add_argument("--curve-prompt-lr", type=float, default=0.01)
    parser.add_argument("--curve-early-stopping-patience", type=int, default=10)
    parser.add_argument("--top-prompt-lr", type=float, default=0.001)
    parser.add_argument("--top-prompt-ids", nargs="+", default=["label_only", "a", "of"])
    parser.add_argument("--sensitivity-prompt", type=str, default="a ")
    parser.add_argument("--prompt-lr-grid", type=float, nargs="+", default=[0.001])
    parser.add_argument("--epochs-grid", type=int, nargs="+", default=[10, 30, 50])
    parser.add_argument("--samples-per-class-grid", type=int, nargs="+", default=[50, 100, 200])
    parser.add_argument("--coop-n-ctx-grid", type=int, nargs="+", default=[2, 4, 8])
    parser.add_argument("--neigh-num-grid", type=int, nargs="+", default=[1, 3, 5])
    return parser.parse_args()


def make_runner_args(
    args: argparse.Namespace,
    prompt_template: str,
    overrides: dict[str, Any] | None = None,
) -> SimpleNamespace:
    values = {
        "samples_per_class": args.samples_per_class,
        "epochs": args.epochs,
        "prompt_lr": args.prompt_lr,
        "coop_n_ctx": args.coop_n_ctx,
        "neigh_num": args.neigh_num,
    }
    if overrides:
        values.update(overrides)
    return SimpleNamespace(
        data_dir=args.data_dir,
        model_path=args.model_path,
        splits_dir=args.splits_dir,
        g2p2_dir=args.g2p2_dir,
        output_dir=args.output_dir,
        seeds=args.seeds,
        pseudo_prompt=prompt_template,
        samples_per_class=values["samples_per_class"],
        epochs=values["epochs"],
        prompt_lr=values["prompt_lr"],
        coop_n_ctx=values["coop_n_ctx"],
        neigh_num=values["neigh_num"],
        context_length=args.context_length,
        batch_size=args.batch_size,
        random_seed=args.random_seed,
        device=args.device,
        num_threads=args.num_threads,
        early_stopping_patience=args.early_stopping_patience,
        max_tasks_per_seed=args.max_tasks_per_seed,
        run_hparam_trial=False,
        hparam_trial_lrs=[],
        hparam_trial_seed=None,
        hparam_trial_tasks=0,
        trial_epochs=0,
        figure_tasks_per_seed=args.figure_tasks_per_seed,
    )


def validate_prompt_ids(prompt_ids: list[str]) -> None:
    unknown = sorted(set(prompt_ids) - set(PROMPT_TEMPLATES))
    if unknown:
        valid = ", ".join(PROMPT_TEMPLATES)
        raise ValueError(f"Unknown prompt ids: {unknown}. Valid ids: {valid}")


def load_summary(summary_path: Path) -> dict[str, Any]:
    return json.loads(summary_path.read_text(encoding="utf-8"))


def pseudo_label_stats(pseudo_counts: dict[str, int], confidence: np.ndarray) -> dict[str, Any]:
    nonzero_counts = [count for count in pseudo_counts.values() if count > 0]
    return {
        "pseudo_classes": len(nonzero_counts),
        "missing_classes": len(pseudo_counts) - len(nonzero_counts),
        "min_pseudo_count": int(min(nonzero_counts)) if nonzero_counts else 0,
        "max_pseudo_count": int(max(nonzero_counts)) if nonzero_counts else 0,
        "mean_confidence": float(np.mean(confidence)),
        "p10_confidence": float(np.percentile(confidence, 10)),
        "p90_confidence": float(np.percentile(confidence, 90)),
    }


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_dict_rows(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_barh(path: Path, labels: list[str], values: list[float], title: str, xlabel: str, top_k: int = 25) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pairs = sorted(zip(labels, values), key=lambda item: item[1], reverse=True)[:top_k]
    plot_labels = [label for label, _ in pairs][::-1]
    plot_values = [value for _, value in pairs][::-1]
    fig, ax = plt.subplots(figsize=(10, max(5, 0.25 * len(plot_labels))))
    ax.barh(plot_labels, plot_values)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_hist(path: Path, values: list[float], title: str, xlabel: str, bins: int = 40) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(values, bins=bins)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Count")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def pearson_corr(xs: list[float], ys: list[float]) -> float:
    x = np.array(xs, dtype=float)
    y = np.array(ys, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 2:
        return float("nan")
    x = x[mask]
    y = y[mask]
    if np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def load_experiment_context(args: argparse.Namespace) -> dict[str, Any]:
    if args.num_threads > 0:
        torch.set_num_threads(args.num_threads)
    runner.setup_seed(args.random_seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = runner.choose_device(args.device)
    print(f"device: {device}")
    model_module, coop_module = runner.load_g2p2_modules(args.g2p2_dir)
    data = runner.load_cora(args.data_dir, device)
    g2p2_args = runner.make_g2p2_args(make_runner_args(args, "a "))
    clip_model = runner.load_clip_model(model_module, g2p2_args, args.model_path, device)
    node_embeddings = runner.precompute_node_embeddings(clip_model, data["node_features"], data["edge_index"])
    neighbors = runner.build_neighbors(data["edge_np"], len(data["titles"]))
    return {
        "device": device,
        "model_module": model_module,
        "coop_module": coop_module,
        "data": data,
        "g2p2_args": g2p2_args,
        "clip_model": clip_model,
        "node_embeddings": node_embeddings,
        "neighbors": neighbors,
    }


def run_eda(args: argparse.Namespace) -> dict[str, Any]:
    output_dir = args.output_dir / "eda"
    figures_dir = output_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    data = runner.load_cora(args.data_dir, torch.device("cpu"))
    labels = data["classnames"]
    true_labels = data["true_labels"]
    titles = data["titles"]
    degrees = np.bincount(data["edge_np"][0], minlength=len(titles)).astype(int)
    text_lengths = [len(title.split()) for title in titles]

    true_counts = Counter(label for label in true_labels if label != "nan")
    true_rows = [{"label": label, "count": true_counts.get(label, 0)} for label in labels]
    write_dict_rows(output_dir / "true_label_distribution.csv", true_rows)
    save_barh(
        figures_dir / "true_label_distribution_top25.png",
        [row["label"] for row in true_rows],
        [row["count"] for row in true_rows],
        "True label distribution (top 25)",
        "Nodes",
    )

    text_rows = [{"node_id": idx, "text_length": length} for idx, length in enumerate(text_lengths)]
    degree_rows = [{"node_id": idx, "degree": int(degree)} for idx, degree in enumerate(degrees)]
    write_dict_rows(output_dir / "text_lengths.csv", text_rows)
    write_dict_rows(output_dir / "graph_degrees.csv", degree_rows)
    save_hist(figures_dir / "text_length_distribution.png", text_lengths, "Text length distribution", "Words")
    save_hist(figures_dir / "graph_degree_distribution.png", degrees.tolist(), "Graph degree distribution", "Degree")

    pseudo_rows = read_csv_rows(args.baseline_pseudo)
    pseudo_counts = Counter(row["pseudo_label"] for row in pseudo_rows)
    pseudo_dist_rows = [{"label": label, "count": pseudo_counts.get(label, 0)} for label in labels]
    write_dict_rows(output_dir / "pseudo_label_distribution.csv", pseudo_dist_rows)
    save_barh(
        figures_dir / "pseudo_label_distribution_top25.png",
        [row["label"] for row in pseudo_dist_rows],
        [row["count"] for row in pseudo_dist_rows],
        "Pseudo-label distribution (top 25)",
        "Nodes",
    )

    confidences = [float(row["confidence"]) for row in pseudo_rows]
    save_hist(figures_dir / "pseudo_confidence_histogram.png", confidences, "Pseudo-label confidence", "Confidence")

    labeled_rows = [row for row in pseudo_rows if row["true_label"] != "nan"]
    pseudo_correct = [row["true_label"] == row["pseudo_label"] for row in labeled_rows]
    pseudo_accuracy = float(np.mean(pseudo_correct)) if pseudo_correct else float("nan")
    confusion: dict[tuple[str, str], int] = defaultdict(int)
    for row in labeled_rows:
        confusion[(row["true_label"], row["pseudo_label"])] += 1
    confusion_rows = []
    for true_label in labels:
        row = {"true_label": true_label}
        for pseudo_label in labels:
            row[pseudo_label] = confusion.get((true_label, pseudo_label), 0)
        confusion_rows.append(row)
    write_dict_rows(output_dir / "pseudo_confusion_matrix.csv", confusion_rows, ["true_label"] + labels)

    task_rows = read_csv_rows(args.baseline_results)
    confidence_by_pseudo_label: dict[str, list[float]] = defaultdict(list)
    count_by_pseudo_label = Counter()
    for row in pseudo_rows:
        confidence_by_pseudo_label[row["pseudo_label"]].append(float(row["confidence"]))
        count_by_pseudo_label[row["pseudo_label"]] += 1

    task_diag_rows: list[dict[str, Any]] = []
    for row in task_rows:
        task_classes = json.loads(row["task_classes"])
        sample_counts = json.loads(row["sample_counts"])
        available_counts = json.loads(row["available_counts"])
        sample_values = [sample_counts.get(label, 0) for label in task_classes]
        available_values = [available_counts.get(label, 0) for label in task_classes]
        class_confidences = [
            float(np.mean(confidence_by_pseudo_label[label]))
            for label in task_classes
            if confidence_by_pseudo_label.get(label)
        ]
        delta = float(row["test_accuracy"]) - float(row["zero_shot_accuracy"])
        min_sample = min(sample_values) if sample_values else 0
        mean_sample = float(np.mean(sample_values)) if sample_values else float("nan")
        cv_sample = float(np.std(sample_values) / mean_sample) if mean_sample else float("nan")
        task_diag_rows.append(
            {
                "seed": int(row["seed"]),
                "task_id": int(row["task_id"]),
                "support_size": int(row["support_size"]),
                "zero_shot_accuracy": float(row["zero_shot_accuracy"]),
                "test_accuracy": float(row["test_accuracy"]),
                "accuracy_delta": delta,
                "final_pseudo_train_acc": float(row["final_pseudo_train_acc"]),
                "min_sample_count": min_sample,
                "mean_sample_count": mean_sample,
                "sample_count_cv": cv_sample,
                "classes_below_200": sum(value < args.samples_per_class for value in sample_values),
                "min_available_count": min(available_values) if available_values else 0,
                "mean_task_pseudo_confidence": float(np.mean(class_confidences)) if class_confidences else float("nan"),
                "task_classes": json.dumps(task_classes),
            }
        )
    write_dict_rows(output_dir / "task_diagnostics.csv", task_diag_rows)

    corr_features = [
        "support_size",
        "final_pseudo_train_acc",
        "min_sample_count",
        "mean_sample_count",
        "sample_count_cv",
        "classes_below_200",
        "min_available_count",
        "mean_task_pseudo_confidence",
        "zero_shot_accuracy",
    ]
    corr_rows = [
        {
            "feature": feature,
            "pearson_corr_with_accuracy_delta": pearson_corr(
                [float(row[feature]) for row in task_diag_rows],
                [float(row["accuracy_delta"]) for row in task_diag_rows],
            ),
        }
        for feature in corr_features
    ]
    write_dict_rows(output_dir / "task_delta_correlations.csv", corr_rows)

    deltas = [row["accuracy_delta"] for row in task_diag_rows]
    save_hist(figures_dir / "task_accuracy_delta_histogram.png", deltas, "Tuned - zero-shot accuracy delta", "Delta")

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(
        [row["support_size"] for row in task_diag_rows],
        [row["accuracy_delta"] for row in task_diag_rows],
        alpha=0.75,
    )
    ax.axhline(0, color="black", linewidth=1)
    ax.set_xlabel("Support size")
    ax.set_ylabel("Tuned - zero-shot accuracy")
    ax.set_title("Support size vs task accuracy delta")
    fig.tight_layout()
    fig.savefig(figures_dir / "support_size_vs_accuracy_delta.png", dpi=160)
    plt.close(fig)

    summary = {
        "num_nodes": len(titles),
        "num_labeled_nodes": sum(label != "nan" for label in true_labels),
        "num_classes": len(labels),
        "num_edges_undirected_index": int(data["edge_np"].shape[1]),
        "text_length_mean": float(np.mean(text_lengths)),
        "text_length_p95": float(np.percentile(text_lengths, 95)),
        "degree_mean": float(np.mean(degrees)),
        "degree_p95": float(np.percentile(degrees, 95)),
        "pseudo_label_accuracy_on_labeled_nodes": pseudo_accuracy,
        "pseudo_confidence_mean": float(np.mean(confidences)),
        "task_accuracy_delta_mean": float(np.mean(deltas)),
        "task_accuracy_delta_positive_count": int(sum(delta > 0 for delta in deltas)),
        "task_accuracy_delta_negative_count": int(sum(delta < 0 for delta in deltas)),
    }
    (output_dir / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_prompt_sweep(args: argparse.Namespace, context: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    validate_prompt_ids(args.prompt_ids)
    if context is None:
        context = load_experiment_context(args)

    device = context["device"]
    model_module = context["model_module"]
    coop_module = context["coop_module"]
    data = context["data"]
    g2p2_args = context["g2p2_args"]
    clip_model = context["clip_model"]
    node_embeddings = context["node_embeddings"]
    neighbors = context["neighbors"]

    prompt_sweep_dir = args.output_dir / "prompt_sweep"
    prompt_sweep_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, Any]] = []

    for prompt_id in args.prompt_ids:
        prompt_template = PROMPT_TEMPLATES[prompt_id]
        prompt_dir = prompt_sweep_dir / prompt_id
        prompt_dir.mkdir(parents=True, exist_ok=True)
        summary_path = prompt_dir / "results_summary.json"
        results_path = prompt_dir / "results_by_task.csv"
        pseudo_path = prompt_dir / "pseudo_labels.csv"

        if args.resume and summary_path.exists() and results_path.exists() and pseudo_path.exists():
            print(f"prompt {prompt_id}: reusing existing results")
            summary = load_summary(summary_path)
            stats = summary.get("pseudo_label_stats", {})
        else:
            print(f"prompt {prompt_id!r}: running template {prompt_template!r}")
            prompt_args = make_runner_args(args, prompt_template)
            class_embeddings = runner.encode_class_prompts(
                clip_model,
                model_module,
                data["classnames"],
                prompt_template,
                args.context_length,
                device,
            )
            pseudo_ids, confidence, _ = runner.make_pseudo_labels(node_embeddings, class_embeddings)
            pseudo_counts = runner.write_pseudo_labels(
                prompt_dir,
                pseudo_ids,
                confidence,
                data["classnames"],
                data["true_labels"],
            )
            rows, zero_rows = runner.run_full_experiment(
                prompt_args,
                g2p2_args,
                coop_module,
                clip_model,
                node_embeddings,
                class_embeddings,
                pseudo_ids,
                data["classnames"],
                data["true_labels"],
                data["titles"],
                neighbors,
                device,
                args.prompt_lr,
                prompt_dir,
            )
            runner.write_results_csv(results_path, rows, zero_rows)
            summary = runner.summarize_results(rows, zero_rows, args.prompt_lr, prompt_args, pseudo_counts, [])
            stats = pseudo_label_stats(pseudo_counts, confidence)
            summary["prompt_id"] = prompt_id
            summary["prompt_template"] = prompt_template
            summary["pseudo_label_stats"] = stats
            summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            runner.write_report(prompt_dir / "report.md", summary, rows)

        final = summary["final"]
        summary_rows.append(
            {
                "prompt_id": prompt_id,
                "prompt_template": prompt_template,
                "zero_shot_accuracy_mean": final["zero_shot_accuracy_mean"],
                "zero_shot_accuracy_std": final["zero_shot_accuracy_std"],
                "pseudo_tuned_accuracy_mean": final["pseudo_tuned_accuracy_mean"],
                "pseudo_tuned_accuracy_std": final["pseudo_tuned_accuracy_std"],
                "tuned_minus_zero": final["pseudo_tuned_accuracy_mean"] - final["zero_shot_accuracy_mean"],
                "pseudo_classes": stats.get("pseudo_classes"),
                "missing_classes": stats.get("missing_classes"),
                "mean_confidence": stats.get("mean_confidence"),
                "p10_confidence": stats.get("p10_confidence"),
                "p90_confidence": stats.get("p90_confidence"),
            }
        )

    write_prompt_summary(args.output_dir / "prompt_sweep_summary.csv", summary_rows)
    write_prompt_figures(args.output_dir, summary_rows)
    write_analysis_report(args.output_dir / "analysis_report.md", summary_rows, args)
    return summary_rows


def write_prompt_summary(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "prompt_id",
        "prompt_template",
        "zero_shot_accuracy_mean",
        "zero_shot_accuracy_std",
        "pseudo_tuned_accuracy_mean",
        "pseudo_tuned_accuracy_std",
        "tuned_minus_zero",
        "pseudo_classes",
        "missing_classes",
        "mean_confidence",
        "p10_confidence",
        "p90_confidence",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_prompt_figures(output_dir: Path, rows: list[dict[str, Any]]) -> None:
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    labels = [row["prompt_id"] for row in rows]
    x = np.arange(len(rows))
    width = 0.38

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x - width / 2, [100 * row["zero_shot_accuracy_mean"] for row in rows], width, label="Zero-shot")
    ax.bar(x + width / 2, [100 * row["pseudo_tuned_accuracy_mean"] for row in rows], width, label="Pseudo-tuned")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Prompt template sweep")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "prompt_sweep_accuracy.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.bar(x, [row["pseudo_classes"] for row in rows])
    ax.axhline(70, color="black", linewidth=1, linestyle="--", label="70 Cora classes")
    ax.set_ylabel("Pseudo-labeled classes")
    ax.set_title("Pseudo-label class coverage by prompt")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "prompt_sweep_class_coverage.png", dpi=160)
    plt.close(fig)


def format_value(value: Any) -> str:
    return str(value).replace(".", "_")


def sensitivity_configs(args: argparse.Namespace) -> list[dict[str, Any]]:
    baseline = {
        "prompt_lr": args.prompt_lr,
        "epochs": args.epochs,
        "samples_per_class": args.samples_per_class,
        "coop_n_ctx": args.coop_n_ctx,
        "neigh_num": args.neigh_num,
    }
    configs = [
        {
            "config_id": "baseline",
            "varied_param": "baseline",
            "varied_value": "baseline",
            **baseline,
        }
    ]
    grids = {
        "prompt_lr": args.prompt_lr_grid,
        "epochs": args.epochs_grid,
        "samples_per_class": args.samples_per_class_grid,
        "coop_n_ctx": args.coop_n_ctx_grid,
        "neigh_num": args.neigh_num_grid,
    }
    for param, values in grids.items():
        for value in values:
            if value == baseline[param]:
                continue
            config = dict(baseline)
            config[param] = value
            configs.append(
                {
                    "config_id": f"{param}_{format_value(value)}",
                    "varied_param": param,
                    "varied_value": value,
                    **config,
                }
            )
    return configs


def run_sensitivity(args: argparse.Namespace, context: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    if context is None:
        context = load_experiment_context(args)

    device = context["device"]
    model_module = context["model_module"]
    coop_module = context["coop_module"]
    data = context["data"]
    clip_model = context["clip_model"]
    node_embeddings = context["node_embeddings"]
    neighbors = context["neighbors"]

    sensitivity_dir = args.output_dir / "sensitivity"
    sensitivity_dir.mkdir(parents=True, exist_ok=True)

    class_embeddings = runner.encode_class_prompts(
        clip_model,
        model_module,
        data["classnames"],
        args.sensitivity_prompt,
        args.context_length,
        device,
    )
    pseudo_ids, confidence, _ = runner.make_pseudo_labels(node_embeddings, class_embeddings)
    pseudo_counts = runner.write_pseudo_labels(
        sensitivity_dir,
        pseudo_ids,
        confidence,
        data["classnames"],
        data["true_labels"],
    )

    summary_rows: list[dict[str, Any]] = []
    for config in sensitivity_configs(args):
        config_dir = sensitivity_dir / config["config_id"]
        config_dir.mkdir(parents=True, exist_ok=True)
        summary_path = config_dir / "results_summary.json"
        results_path = config_dir / "results_by_task.csv"

        if args.resume and summary_path.exists() and results_path.exists():
            print(f"sensitivity {config['config_id']}: reusing existing results")
            summary = load_summary(summary_path)
        else:
            print(f"sensitivity {config['config_id']}: running")
            prompt_args = make_runner_args(
                args,
                args.sensitivity_prompt,
                overrides={
                    "prompt_lr": config["prompt_lr"],
                    "epochs": config["epochs"],
                    "samples_per_class": config["samples_per_class"],
                    "coop_n_ctx": config["coop_n_ctx"],
                    "neigh_num": config["neigh_num"],
                },
            )
            g2p2_args = runner.make_g2p2_args(prompt_args)
            rows, zero_rows = runner.run_full_experiment(
                prompt_args,
                g2p2_args,
                coop_module,
                clip_model,
                node_embeddings,
                class_embeddings,
                pseudo_ids,
                data["classnames"],
                data["true_labels"],
                data["titles"],
                neighbors,
                device,
                config["prompt_lr"],
                config_dir,
            )
            runner.write_results_csv(results_path, rows, zero_rows)
            summary = runner.summarize_results(rows, zero_rows, config["prompt_lr"], prompt_args, pseudo_counts, [])
            summary["sensitivity_config"] = config
            summary["sensitivity_prompt"] = args.sensitivity_prompt
            summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        final = summary["final"]
        summary_rows.append(
            {
                "config_id": config["config_id"],
                "varied_param": config["varied_param"],
                "varied_value": config["varied_value"],
                "prompt_lr": config["prompt_lr"],
                "epochs": config["epochs"],
                "samples_per_class": config["samples_per_class"],
                "coop_n_ctx": config["coop_n_ctx"],
                "neigh_num": config["neigh_num"],
                "zero_shot_accuracy_mean": final["zero_shot_accuracy_mean"],
                "zero_shot_accuracy_std": final["zero_shot_accuracy_std"],
                "pseudo_tuned_accuracy_mean": final["pseudo_tuned_accuracy_mean"],
                "pseudo_tuned_accuracy_std": final["pseudo_tuned_accuracy_std"],
                "tuned_minus_zero": final["pseudo_tuned_accuracy_mean"] - final["zero_shot_accuracy_mean"],
            }
        )

    write_sensitivity_summary(args.output_dir / "sensitivity_summary.csv", summary_rows)
    write_sensitivity_figures(args.output_dir, summary_rows)
    return summary_rows


def write_sensitivity_summary(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "config_id",
        "varied_param",
        "varied_value",
        "prompt_lr",
        "epochs",
        "samples_per_class",
        "coop_n_ctx",
        "neigh_num",
        "zero_shot_accuracy_mean",
        "zero_shot_accuracy_std",
        "pseudo_tuned_accuracy_mean",
        "pseudo_tuned_accuracy_std",
        "tuned_minus_zero",
    ]
    write_dict_rows(path, rows, fieldnames)


def write_sensitivity_figures(output_dir: Path, rows: list[dict[str, Any]]) -> None:
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    labels = [row["config_id"] for row in rows]
    x = np.arange(len(rows))

    fig, ax = plt.subplots(figsize=(13, 5))
    ax.bar(x, [100 * row["pseudo_tuned_accuracy_mean"] for row in rows])
    ax.set_ylabel("Pseudo-tuned accuracy (%)")
    ax.set_title("One-at-a-time sensitivity accuracy")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right")
    fig.tight_layout()
    fig.savefig(figures_dir / "sensitivity_accuracy.png", dpi=160)
    plt.close(fig)

    baseline_row = next(row for row in rows if row["config_id"] == "baseline")
    baseline_acc = baseline_row["pseudo_tuned_accuracy_mean"]
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.bar(x, [100 * (row["pseudo_tuned_accuracy_mean"] - baseline_acc) for row in rows])
    ax.axhline(0, color="black", linewidth=1)
    ax.set_ylabel("Accuracy delta vs baseline (%)")
    ax.set_title("One-at-a-time sensitivity delta")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right")
    fig.tight_layout()
    fig.savefig(figures_dir / "sensitivity_delta_vs_baseline.png", dpi=160)
    plt.close(fig)


def run_coop_n_ctx_figure(args: argparse.Namespace) -> str:
    import seaborn as sns

    summary_rows = rows_from_summary_csv(args.output_dir / "sensitivity_summary.csv")
    by_ctx: dict[int, dict[str, Any]] = {}
    for row in summary_rows:
        if row["config_id"] == "baseline" or row.get("varied_param") == "coop_n_ctx":
            by_ctx[int(row["coop_n_ctx"])] = row

    for ctx in [2, 4, 8, 16]:
        if ctx in by_ctx:
            continue
        config_id = "baseline" if ctx == 4 else f"coop_n_ctx_{ctx}"
        summary_path = args.output_dir / "sensitivity" / config_id / "results_summary.json"
        if not summary_path.exists():
            continue
        with summary_path.open("r", encoding="utf-8") as handle:
            summary = json.load(handle)
        final = summary["final"]
        by_ctx[ctx] = {
            "coop_n_ctx": ctx,
            "pseudo_tuned_accuracy_mean": final["pseudo_tuned_accuracy_mean"],
            "pseudo_tuned_accuracy_std": final["pseudo_tuned_accuracy_std"],
        }

    missing = [ctx for ctx in [2, 4, 8, 16] if ctx not in by_ctx]
    if missing:
        raise FileNotFoundError(
            "Missing coop_n_ctx results in sensitivity_summary.csv and sensitivity result folders: "
            f"{missing}. Run sensitivity for these ctx values first."
        )

    plot_rows = [
        {
            "coop_n_ctx": ctx,
            "pseudo_tuned_accuracy": 100.0 * by_ctx[ctx]["pseudo_tuned_accuracy_mean"],
            "std": 100.0 * by_ctx[ctx]["pseudo_tuned_accuracy_std"],
        }
        for ctx in [2, 4, 8, 16]
    ]
    figures_dir = args.output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid", context="talk")
    fig, ax = plt.subplots(figsize=(10, 6))
    plot_data = {
        "coop_n_ctx": [row["coop_n_ctx"] for row in plot_rows],
        "pseudo_tuned_accuracy": [row["pseudo_tuned_accuracy"] for row in plot_rows],
    }
    sns.lineplot(
        data=plot_data,
        x="coop_n_ctx",
        y="pseudo_tuned_accuracy",
        marker="o",
        markersize=12,
        linewidth=3.5,
        color="#F34D37",
        ax=ax,
    )
    ax.errorbar(
        [row["coop_n_ctx"] for row in plot_rows],
        [row["pseudo_tuned_accuracy"] for row in plot_rows],
        yerr=[row["std"] for row in plot_rows],
        fmt="none",
        ecolor="#F34D37",
        elinewidth=2.5,
        capsize=7,
        alpha=0.8,
    )
    ax.set_xlabel("Number of context tokens", fontsize=20, fontweight="bold", labelpad=12)
    ax.set_ylabel("Pseudo-tuned Accuracy (%)", fontsize=20, fontweight="bold", labelpad=12)
    ax.set_xticks([2, 4, 8, 16])
    ax.tick_params(axis="both", labelsize=16)
    for row in plot_rows:
        ax.annotate(
            f"{row['pseudo_tuned_accuracy']:.2f}",
            (row["coop_n_ctx"], row["pseudo_tuned_accuracy"]),
            textcoords="offset points",
            xytext=(0, 14),
            ha="center",
            fontsize=15,
            fontweight="bold",
        )
    fig.tight_layout()
    png_path = figures_dir / "coop_n_ctx_accuracy_line.png"
    svg_path = figures_dir / "coop_n_ctx_accuracy_line.svg"
    fig.savefig(png_path, dpi=220)
    fig.savefig(svg_path)
    plt.close(fig)
    return str(png_path)


def run_samples_per_class_figure(args: argparse.Namespace) -> str:
    import seaborn as sns

    summary_rows = rows_from_summary_csv(args.output_dir / "sensitivity_summary.csv")
    by_samples: dict[int, dict[str, Any]] = {}
    for row in summary_rows:
        if row["config_id"] == "baseline" or row.get("varied_param") == "samples_per_class":
            by_samples[int(row["samples_per_class"])] = row

    sample_values = [10, 50, 100, 200, 300]
    missing = [value for value in sample_values if value not in by_samples]
    if missing:
        raise FileNotFoundError(
            "Missing samples_per_class results in sensitivity_summary.csv: "
            f"{missing}. Run sensitivity for these sample values first."
        )

    plot_rows = [
        {
            "samples_per_class": value,
            "pseudo_tuned_accuracy": 100.0 * by_samples[value]["pseudo_tuned_accuracy_mean"],
            "std": 100.0 * by_samples[value]["pseudo_tuned_accuracy_std"],
        }
        for value in sample_values
    ]
    figures_dir = args.output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid", context="talk")
    fig, ax = plt.subplots(figsize=(11, 6))
    plot_data = {
        "samples_per_class": [row["samples_per_class"] for row in plot_rows],
        "pseudo_tuned_accuracy": [row["pseudo_tuned_accuracy"] for row in plot_rows],
    }
    sns.lineplot(
        data=plot_data,
        x="samples_per_class",
        y="pseudo_tuned_accuracy",
        marker="o",
        markersize=12,
        linewidth=3.5,
        color="#77C0FD",
        ax=ax,
    )
    ax.errorbar(
        [row["samples_per_class"] for row in plot_rows],
        [row["pseudo_tuned_accuracy"] for row in plot_rows],
        yerr=[row["std"] for row in plot_rows],
        fmt="none",
        ecolor="#77C0FD",
        elinewidth=2.5,
        capsize=7,
        alpha=0.85,
    )
    ax.set_xlabel("Samples per Class", fontsize=20, fontweight="bold", labelpad=12)
    ax.set_ylabel("Pseudo-tuned Accuracy (%)", fontsize=20, fontweight="bold", labelpad=12)
    ax.set_xticks(sample_values)
    ax.tick_params(axis="both", labelsize=16)
    for row in plot_rows:
        ax.annotate(
            f"{row['pseudo_tuned_accuracy']:.2f}",
            (row["samples_per_class"], row["pseudo_tuned_accuracy"]),
            textcoords="offset points",
            xytext=(0, 14),
            ha="center",
            fontsize=15,
            fontweight="bold",
        )
    fig.tight_layout()
    png_path = figures_dir / "samples_per_class_accuracy_line.png"
    svg_path = figures_dir / "samples_per_class_accuracy_line.svg"
    fig.savefig(png_path, dpi=220)
    fig.savefig(svg_path)
    plt.close(fig)
    return str(png_path)


def run_neigh_num_figure(args: argparse.Namespace) -> str:
    import seaborn as sns

    summary_rows = rows_from_summary_csv(args.output_dir / "sensitivity_summary.csv")
    by_neigh: dict[int, dict[str, Any]] = {}
    for row in summary_rows:
        if row["config_id"] == "baseline" or row.get("varied_param") == "neigh_num":
            by_neigh[int(row["neigh_num"])] = row

    neigh_values = [1, 3, 5, 7]
    for value in neigh_values:
        if value in by_neigh:
            continue
        config_id = "baseline" if value == 3 else f"neigh_num_{value}"
        summary_path = args.output_dir / "sensitivity" / config_id / "results_summary.json"
        if not summary_path.exists():
            continue
        with summary_path.open("r", encoding="utf-8") as handle:
            summary = json.load(handle)
        final = summary["final"]
        by_neigh[value] = {
            "neigh_num": value,
            "pseudo_tuned_accuracy_mean": final["pseudo_tuned_accuracy_mean"],
            "pseudo_tuned_accuracy_std": final["pseudo_tuned_accuracy_std"],
        }

    missing = [value for value in neigh_values if value not in by_neigh]
    if missing:
        raise FileNotFoundError(
            "Missing neigh_num results in sensitivity_summary.csv and sensitivity result folders: "
            f"{missing}. Run sensitivity for these neighbor values first."
        )

    plot_rows = [
        {
            "neigh_num": value,
            "pseudo_tuned_accuracy": 100.0 * by_neigh[value]["pseudo_tuned_accuracy_mean"],
            "std": 100.0 * by_neigh[value]["pseudo_tuned_accuracy_std"],
        }
        for value in neigh_values
    ]
    figures_dir = args.output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid", context="talk")
    fig, ax = plt.subplots(figsize=(10, 6))
    plot_data = {
        "neigh_num": [row["neigh_num"] for row in plot_rows],
        "pseudo_tuned_accuracy": [row["pseudo_tuned_accuracy"] for row in plot_rows],
    }
    sns.lineplot(
        data=plot_data,
        x="neigh_num",
        y="pseudo_tuned_accuracy",
        marker="o",
        markersize=12,
        linewidth=3.5,
        color="#F34D37",
        ax=ax,
    )
    ax.errorbar(
        [row["neigh_num"] for row in plot_rows],
        [row["pseudo_tuned_accuracy"] for row in plot_rows],
        yerr=[row["std"] for row in plot_rows],
        fmt="none",
        ecolor="#F34D37",
        elinewidth=2.5,
        capsize=7,
        alpha=0.85,
    )
    ax.set_xlabel("Number of neighbors per Support Node", fontsize=20, fontweight="bold", labelpad=12)
    ax.set_ylabel("Pseudo-tuned Accuracy (%)", fontsize=20, fontweight="bold", labelpad=12)
    ax.set_xticks(neigh_values)
    ax.tick_params(axis="both", labelsize=16)
    for row in plot_rows:
        ax.annotate(
            f"{row['pseudo_tuned_accuracy']:.2f}",
            (row["neigh_num"], row["pseudo_tuned_accuracy"]),
            textcoords="offset points",
            xytext=(0, 14),
            ha="center",
            fontsize=15,
            fontweight="bold",
        )
    fig.tight_layout()
    png_path = figures_dir / "neigh_num_accuracy_line.png"
    svg_path = figures_dir / "neigh_num_accuracy_line.svg"
    fig.savefig(png_path, dpi=220)
    fig.savefig(svg_path)
    plt.close(fig)
    return str(png_path)


def run_prompt_lr_figure(args: argparse.Namespace) -> str:
    import seaborn as sns

    summary_rows = rows_from_summary_csv(args.output_dir / "sensitivity_summary.csv")
    by_lr: dict[float, dict[str, Any]] = {}
    for row in summary_rows:
        if row["config_id"] == "baseline" or row.get("varied_param") == "prompt_lr":
            by_lr[float(row["prompt_lr"])] = row

    lr_values = [0.0005, 0.001, 0.002, 0.005, 0.01]
    missing = [value for value in lr_values if value not in by_lr]
    if missing:
        raise FileNotFoundError(
            "Missing prompt_lr results in sensitivity_summary.csv: "
            f"{missing}. Run sensitivity for these learning rates first."
        )

    plot_rows = [
        {
            "prompt_lr": value,
            "label": f"{value:g}",
            "pseudo_tuned_accuracy": 100.0 * by_lr[value]["pseudo_tuned_accuracy_mean"],
            "std": 100.0 * by_lr[value]["pseudo_tuned_accuracy_std"],
        }
        for value in lr_values
    ]
    figures_dir = args.output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid", context="talk")
    fig, ax = plt.subplots(figsize=(13, 6.5))
    plot_data = {
        "prompt_lr": [row["prompt_lr"] for row in plot_rows],
        "pseudo_tuned_accuracy": [row["pseudo_tuned_accuracy"] for row in plot_rows],
    }
    sns.lineplot(
        data=plot_data,
        x="prompt_lr",
        y="pseudo_tuned_accuracy",
        marker="o",
        markersize=12,
        linewidth=3.5,
        color="#77C0FD",
        ax=ax,
    )
    ax.errorbar(
        [row["prompt_lr"] for row in plot_rows],
        [row["pseudo_tuned_accuracy"] for row in plot_rows],
        yerr=[row["std"] for row in plot_rows],
        fmt="none",
        ecolor="#77C0FD",
        elinewidth=2.5,
        capsize=7,
        alpha=0.85,
    )
    ax.set_xlabel("Prompt Learning Rate", fontsize=20, fontweight="bold", labelpad=12)
    ax.set_ylabel("Pseudo-tuned Accuracy (%)", fontsize=20, fontweight="bold", labelpad=12)
    ax.set_xscale("log")
    ax.set_xlim(min(lr_values) / 1.25, max(lr_values) * 1.25)
    ax.set_xticks(lr_values)
    ax.set_xticklabels([row["label"] for row in plot_rows])
    ax.tick_params(axis="both", labelsize=16)
    for row in plot_rows:
        ax.annotate(
            f"{row['pseudo_tuned_accuracy']:.2f}",
            (row["prompt_lr"], row["pseudo_tuned_accuracy"]),
            textcoords="offset points",
            xytext=(0, 14),
            ha="center",
            fontsize=15,
            fontweight="bold",
        )
    fig.tight_layout()
    png_path = figures_dir / "prompt_lr_accuracy_line.png"
    svg_path = figures_dir / "prompt_lr_accuracy_line.svg"
    fig.savefig(png_path, dpi=220)
    fig.savefig(svg_path)
    plt.close(fig)
    return str(png_path)


def run_task_gain_heatmaps(args: argparse.Namespace) -> dict[str, str]:
    import seaborn as sns
    from matplotlib.colors import LinearSegmentedColormap

    rows = read_csv_rows(args.baseline_results)
    seeds = sorted({int(row["seed"]) for row in rows})
    task_ids = sorted({int(row["task_id"]) for row in rows})
    acc_matrix = np.full((len(seeds), len(task_ids)), np.nan, dtype=float)
    f1_matrix = np.full_like(acc_matrix, np.nan)
    seed_to_row = {seed: idx for idx, seed in enumerate(seeds)}
    task_to_col = {task_id: idx for idx, task_id in enumerate(task_ids)}

    for row in rows:
        r = seed_to_row[int(row["seed"])]
        c = task_to_col[int(row["task_id"])]
        acc_matrix[r, c] = 100.0 * (float(row["test_accuracy"]) - float(row["zero_shot_accuracy"]))
        f1_matrix[r, c] = 100.0 * (float(row["test_macro_f1"]) - float(row["zero_shot_macro_f1"]))

    output_dir = args.output_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    def save_heatmap(matrix: np.ndarray, color: str, stem: str) -> str:
        max_abs = float(np.nanmax(np.abs(matrix)))
        cmap = LinearSegmentedColormap.from_list(stem, ["#ffffff", color])
        fig, ax = plt.subplots(figsize=(18, 7))
        sns.heatmap(
            matrix,
            ax=ax,
            cmap=cmap,
            vmin=-max_abs,
            vmax=max_abs,
            annot=True,
            fmt="+.1f",
            linewidths=1.0,
            linecolor="white",
            cbar_kws={"label": "Gain (percentage points)"},
            annot_kws={"fontsize": 14, "fontweight": "bold"},
        )
        ax.set_xlabel("Task ID", fontsize=20, fontweight="bold", labelpad=12)
        ax.set_ylabel("Seed", fontsize=20, fontweight="bold", labelpad=12)
        ax.set_xticklabels([str(task_id) for task_id in task_ids], fontsize=15, rotation=0)
        ax.set_yticklabels([str(seed) for seed in seeds], fontsize=15, rotation=0)
        ax.collections[0].colorbar.ax.tick_params(labelsize=14)
        ax.collections[0].colorbar.set_label("Gain (percentage points)", fontsize=16, fontweight="bold")
        fig.tight_layout()
        png_path = output_dir / f"{stem}.png"
        svg_path = output_dir / f"{stem}.svg"
        fig.savefig(png_path, dpi=220)
        fig.savefig(svg_path)
        plt.close(fig)
        return str(png_path)

    return {
        "accuracy_gain_heatmap": save_heatmap(acc_matrix, "#F34D37", "task_accuracy_gain_heatmap"),
        "macro_f1_gain_heatmap": save_heatmap(f1_matrix, "#77C0FD", "task_macro_f1_gain_heatmap"),
    }


def select_representative_task_rows(task_rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    enriched: list[dict[str, Any]] = []
    for row in task_rows:
        delta = float(row["test_accuracy"]) - float(row["zero_shot_accuracy"])
        enriched.append({**row, "accuracy_delta": delta})

    positive = [row for row in enriched if row["accuracy_delta"] > 0]
    negative = [row for row in enriched if row["accuracy_delta"] < 0]
    selections = [
        ("strong_improve", max(enriched, key=lambda row: row["accuracy_delta"])),
        ("mild_improve", min(positive, key=lambda row: row["accuracy_delta"]) if positive else max(enriched, key=lambda row: row["accuracy_delta"])),
        ("mild_decline", max(negative, key=lambda row: row["accuracy_delta"]) if negative else min(enriched, key=lambda row: row["accuracy_delta"])),
        ("strong_decline", min(enriched, key=lambda row: row["accuracy_delta"])),
    ]
    return [
        {
            "category": category,
            "seed": int(row["seed"]),
            "task_id": int(row["task_id"]),
            "zero_shot_accuracy": float(row["zero_shot_accuracy"]),
            "baseline_tuned_accuracy": float(row["test_accuracy"]),
            "accuracy_delta": float(row["accuracy_delta"]),
            "task_classes": row["task_classes"],
        }
        for category, row in selections
    ]


def run_representative_curves(args: argparse.Namespace, context: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    if context is None:
        context = load_experiment_context(args)

    source_rows = read_csv_rows(args.curve_source_results)
    selected_rows = select_representative_task_rows(source_rows)
    output_dir = args.output_dir / "representative_curves"
    figures_dir = output_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    device = context["device"]
    model_module = context["model_module"]
    coop_module = context["coop_module"]
    data = context["data"]
    clip_model = context["clip_model"]
    node_embeddings = context["node_embeddings"]
    neighbors = context["neighbors"]

    curve_args = make_runner_args(args, args.curve_prompt, overrides={"prompt_lr": args.curve_prompt_lr})
    g2p2_args = runner.make_g2p2_args(curve_args)
    class_embeddings = runner.encode_class_prompts(
        clip_model,
        model_module,
        data["classnames"],
        args.curve_prompt,
        args.context_length,
        device,
    )
    pseudo_ids, _, _ = runner.make_pseudo_labels(node_embeddings, class_embeddings)

    curve_fieldnames = [
        "epoch",
        "loss",
        "pseudo_train_acc",
        "val_accuracy",
        "val_macro_f1",
    ]
    output_rows: list[dict[str, Any]] = []
    for selected in selected_rows:
        seed = int(selected["seed"])
        task_id = int(selected["task_id"])
        split = torch.load(args.splits_dir / f"cora_org_data_seed{seed}", map_location="cpu")
        task_class_ids = list(map(int, split["task_list"][task_id]))
        curve_name = f"curve_{selected['category']}_seed{seed}_task{task_id}"
        runner.setup_seed(args.random_seed + seed * 1000 + task_id)
        task_result = runner.run_single_task(
            args=curve_args,
            g2p2_args=g2p2_args,
            coop_module=coop_module,
            clip_model=clip_model,
            node_embeddings=node_embeddings,
            pseudo_ids=pseudo_ids,
            classnames=data["classnames"],
            true_labels=data["true_labels"],
            titles=data["titles"],
            neighbors=neighbors,
            seed=seed,
            task_id=task_id,
            task_class_ids=task_class_ids,
            val_idx=split["val_idx"][task_id],
            test_idx=split["test_idx"][task_id],
            device=device,
            epochs=args.epochs,
            prompt_lr=args.curve_prompt_lr,
            record_curve=True,
            figures_dir=figures_dir,
            curve_name=curve_name,
            early_stopping_patience=args.curve_early_stopping_patience,
        )
        curve_csv = output_dir / f"{curve_name}.csv"
        write_dict_rows(curve_csv, task_result["curve_rows"], curve_fieldnames)
        output_rows.append(
            {
                **selected,
                "curve_prompt": args.curve_prompt,
                "curve_prompt_lr": args.curve_prompt_lr,
                "epochs": args.epochs,
                "epochs_ran": task_result["epochs_ran"],
                "best_epoch": task_result["best_epoch"],
                "best_val_accuracy": task_result["best_val_accuracy"],
                "early_stopping_patience": args.curve_early_stopping_patience,
                "curve_csv": str(curve_csv),
                "curve_path": task_result["curve_path"],
                "rerun_tuned_accuracy": task_result["test_accuracy"],
                "rerun_tuned_macro_f1": task_result["test_macro_f1"],
            }
        )

    write_dict_rows(
        output_dir / "selected_tasks.csv",
        output_rows,
        [
            "category",
            "seed",
            "task_id",
            "zero_shot_accuracy",
            "baseline_tuned_accuracy",
            "accuracy_delta",
            "rerun_tuned_accuracy",
            "rerun_tuned_macro_f1",
            "curve_prompt",
            "curve_prompt_lr",
            "epochs",
            "epochs_ran",
            "best_epoch",
            "best_val_accuracy",
            "early_stopping_patience",
            "curve_csv",
            "curve_path",
            "task_classes",
        ],
    )
    return output_rows


def run_pseudo_quality(args: argparse.Namespace) -> dict[str, Any]:
    output_dir = args.output_dir / "pseudo_quality"
    figures_dir = output_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    data = runner.load_cora(args.data_dir, torch.device("cpu"))
    labels = data["classnames"]
    pseudo_rows = read_csv_rows(args.baseline_pseudo)
    labeled_rows = [row for row in pseudo_rows if row["true_label"] != "nan"]

    y_true = [row["true_label"] for row in labeled_rows]
    y_pred = [row["pseudo_label"] for row in labeled_rows]
    confidences = [float(row["confidence"]) for row in pseudo_rows]
    labeled_confidences = [float(row["confidence"]) for row in labeled_rows]
    pseudo_counts = Counter(row["pseudo_label"] for row in pseudo_rows)
    labeled_pseudo_counts = Counter(y_pred)
    true_counts = Counter(y_true)

    correct = [true == pred for true, pred in zip(y_true, y_pred)]
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        zero_division=0,
    )
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        average="macro",
        zero_division=0,
    )

    per_class_rows = []
    for idx, label in enumerate(labels):
        per_class_rows.append(
            {
                "label": label,
                "true_support_labeled": int(true_counts.get(label, 0)),
                "pseudo_count_all_nodes": int(pseudo_counts.get(label, 0)),
                "pseudo_count_labeled_nodes": int(labeled_pseudo_counts.get(label, 0)),
                "precision": float(precision[idx]),
                "recall": float(recall[idx]),
                "f1": float(f1[idx]),
                "support": int(support[idx]),
            }
        )
    write_dict_rows(output_dir / "per_class_quality.csv", per_class_rows)

    summary = {
        "num_nodes": len(pseudo_rows),
        "num_labeled_nodes": len(labeled_rows),
        "num_classes": len(labels),
        "pseudo_label_accuracy_on_labeled_nodes": float(np.mean(correct)) if correct else float("nan"),
        "macro_precision_on_labeled_nodes": float(macro_precision),
        "macro_recall_on_labeled_nodes": float(macro_recall),
        "macro_f1_on_labeled_nodes": float(macro_f1),
        "mean_confidence_all_nodes": float(np.mean(confidences)),
        "mean_confidence_labeled_nodes": float(np.mean(labeled_confidences)),
        "pseudo_label_class_coverage": int(sum(pseudo_counts.get(label, 0) > 0 for label in labels)),
        "missing_pseudo_label_classes": int(sum(pseudo_counts.get(label, 0) == 0 for label in labels)),
        "min_pseudo_count_nonzero": int(min(count for count in (pseudo_counts.get(label, 0) for label in labels) if count > 0)),
        "max_pseudo_count": int(max(pseudo_counts.get(label, 0) for label in labels)),
    }
    write_dict_rows(output_dir / "summary.csv", [summary])
    save_barh(
        figures_dir / "pseudo_label_counts_by_class_top25.png",
        [row["label"] for row in per_class_rows],
        [row["pseudo_count_all_nodes"] for row in per_class_rows],
        "Pseudo-label counts by class (top 25)",
        "Pseudo-labeled nodes",
    )
    return summary


def paired_test(
    comparison_id: str,
    zero_rows: list[dict[str, str]],
    tuned_rows: list[dict[str, str]],
    tuned_label: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    zero_by_key = {(int(row["seed"]), int(row["task_id"])): row for row in zero_rows}
    tuned_by_key = {(int(row["seed"]), int(row["task_id"])): row for row in tuned_rows}
    keys = sorted(set(zero_by_key) & set(tuned_by_key))
    zero = np.array([float(zero_by_key[key]["zero_shot_accuracy"]) for key in keys], dtype=float)
    tuned = np.array([float(tuned_by_key[key]["test_accuracy"]) for key in keys], dtype=float)
    diff = tuned - zero

    if scipy_stats is not None and len(keys) > 1:
        t_result = scipy_stats.ttest_rel(tuned, zero, nan_policy="omit")
        try:
            w_result = scipy_stats.wilcoxon(diff, alternative="two-sided")
            wilcoxon_statistic = float(w_result.statistic)
            wilcoxon_p_value = float(w_result.pvalue)
        except ValueError:
            wilcoxon_statistic = float("nan")
            wilcoxon_p_value = float("nan")
        t_statistic = float(t_result.statistic)
        t_p_value = float(t_result.pvalue)
    else:
        t_statistic = float("nan")
        t_p_value = float("nan")
        wilcoxon_statistic = float("nan")
        wilcoxon_p_value = float("nan")

    summary = {
        "comparison_id": comparison_id,
        "tuned_label": tuned_label,
        "n_tasks": len(keys),
        "zero_shot_mean": float(np.mean(zero)),
        "tuned_mean": float(np.mean(tuned)),
        "mean_difference": float(np.mean(diff)),
        "std_difference": float(np.std(diff)),
        "median_difference": float(np.median(diff)),
        "win_count": int(np.sum(diff > 0)),
        "loss_count": int(np.sum(diff < 0)),
        "tie_count": int(np.sum(diff == 0)),
        "paired_t_statistic": t_statistic,
        "paired_t_p_value": t_p_value,
        "wilcoxon_statistic": wilcoxon_statistic,
        "wilcoxon_p_value": wilcoxon_p_value,
    }
    diff_rows = [
        {
            "comparison_id": comparison_id,
            "seed": key[0],
            "task_id": key[1],
            "zero_shot_accuracy": float(zero_by_key[key]["zero_shot_accuracy"]),
            "tuned_accuracy": float(tuned_by_key[key]["test_accuracy"]),
            "difference": float(tuned_by_key[key]["test_accuracy"]) - float(zero_by_key[key]["zero_shot_accuracy"]),
        }
        for key in keys
    ]
    return summary, diff_rows


def run_significance(args: argparse.Namespace) -> list[dict[str, Any]]:
    output_dir = args.output_dir / "significance"
    figures_dir = output_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    baseline_rows = read_csv_rows(args.baseline_results)
    lr001_path = args.output_dir / "sensitivity" / "prompt_lr_0_001" / "results_by_task.csv"
    lr001_rows = read_csv_rows(lr001_path)

    comparisons: list[dict[str, Any]] = []
    diff_rows_all: list[dict[str, Any]] = []
    baseline_summary, baseline_diff_rows = paired_test(
        "zero_vs_baseline_tuned",
        baseline_rows,
        baseline_rows,
        "baseline_tuned_lr0.01",
    )
    lr001_summary, lr001_diff_rows = paired_test(
        "zero_vs_lr001_tuned",
        baseline_rows,
        lr001_rows,
        "best_sensitivity_tuned_lr0.001",
    )
    comparisons.extend([baseline_summary, lr001_summary])
    diff_rows_all.extend(baseline_diff_rows + lr001_diff_rows)

    write_dict_rows(output_dir / "paired_tests.csv", comparisons)
    write_dict_rows(output_dir / "paired_differences.csv", diff_rows_all)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for comparison in comparisons:
        diffs = [row["difference"] for row in diff_rows_all if row["comparison_id"] == comparison["comparison_id"]]
        ax.hist(diffs, bins=20, alpha=0.55, label=comparison["comparison_id"])
    ax.axvline(0, color="black", linewidth=1)
    ax.set_xlabel("Tuned - zero-shot accuracy")
    ax.set_ylabel("Task count")
    ax.set_title("Paired task-level accuracy differences")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "paired_difference_histogram.png", dpi=160)
    plt.close(fig)
    return comparisons


def write_top_prompt_lr001_summary(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "prompt_id",
        "prompt_template",
        "prompt_lr",
        "zero_shot_accuracy_mean",
        "zero_shot_accuracy_std",
        "pseudo_tuned_accuracy_mean",
        "pseudo_tuned_accuracy_std",
        "tuned_minus_zero",
        "pseudo_classes",
        "missing_classes",
        "mean_confidence",
        "p10_confidence",
        "p90_confidence",
    ]
    write_dict_rows(path, rows, fieldnames)


def run_top_prompt_lr001(args: argparse.Namespace, context: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    validate_prompt_ids(args.top_prompt_ids)
    if context is None:
        context = load_experiment_context(args)

    device = context["device"]
    model_module = context["model_module"]
    coop_module = context["coop_module"]
    data = context["data"]
    clip_model = context["clip_model"]
    node_embeddings = context["node_embeddings"]
    neighbors = context["neighbors"]
    output_dir = args.output_dir / "top_prompt_lr001"
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict[str, Any]] = []
    for prompt_id in args.top_prompt_ids:
        prompt_template = PROMPT_TEMPLATES[prompt_id]
        prompt_dir = output_dir / prompt_id
        prompt_dir.mkdir(parents=True, exist_ok=True)
        summary_path = prompt_dir / "results_summary.json"
        results_path = prompt_dir / "results_by_task.csv"
        pseudo_path = prompt_dir / "pseudo_labels.csv"

        if args.resume and summary_path.exists() and results_path.exists() and pseudo_path.exists():
            print(f"top prompt lr001 {prompt_id}: reusing existing results")
            summary = load_summary(summary_path)
            stats = summary.get("pseudo_label_stats", {})
        elif (
            prompt_id == "a"
            and abs(args.top_prompt_lr - 0.001) < 1e-12
            and (args.output_dir / "sensitivity" / "prompt_lr_0_001" / "results_summary.json").exists()
            and (args.output_dir / "sensitivity" / "prompt_lr_0_001" / "results_by_task.csv").exists()
            and (args.output_dir / "sensitivity" / "pseudo_labels.csv").exists()
        ):
            print("top prompt lr001 a: reusing sensitivity prompt_lr_0_001 results")
            source_summary_path = args.output_dir / "sensitivity" / "prompt_lr_0_001" / "results_summary.json"
            source_results_path = args.output_dir / "sensitivity" / "prompt_lr_0_001" / "results_by_task.csv"
            source_pseudo_path = args.output_dir / "sensitivity" / "pseudo_labels.csv"
            shutil.copyfile(source_results_path, results_path)
            shutil.copyfile(source_pseudo_path, pseudo_path)
            summary = load_summary(source_summary_path)
            pseudo_counts = summary.get("pseudo_label_distribution", {})
            confidence = np.array([float(row["confidence"]) for row in read_csv_rows(source_pseudo_path)], dtype=float)
            stats = pseudo_label_stats(pseudo_counts, confidence)
            summary["prompt_id"] = prompt_id
            summary["prompt_template"] = prompt_template
            summary["pseudo_label_stats"] = stats
            summary["top_prompt_lr"] = args.top_prompt_lr
            summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        else:
            print(f"top prompt lr001 {prompt_id!r}: running template {prompt_template!r}")
            prompt_args = make_runner_args(args, prompt_template, overrides={"prompt_lr": args.top_prompt_lr})
            g2p2_args = runner.make_g2p2_args(prompt_args)
            class_embeddings = runner.encode_class_prompts(
                clip_model,
                model_module,
                data["classnames"],
                prompt_template,
                args.context_length,
                device,
            )
            pseudo_ids, confidence, _ = runner.make_pseudo_labels(node_embeddings, class_embeddings)
            pseudo_counts = runner.write_pseudo_labels(
                prompt_dir,
                pseudo_ids,
                confidence,
                data["classnames"],
                data["true_labels"],
            )
            rows, zero_rows = runner.run_full_experiment(
                prompt_args,
                g2p2_args,
                coop_module,
                clip_model,
                node_embeddings,
                class_embeddings,
                pseudo_ids,
                data["classnames"],
                data["true_labels"],
                data["titles"],
                neighbors,
                device,
                args.top_prompt_lr,
                prompt_dir,
            )
            runner.write_results_csv(results_path, rows, zero_rows)
            summary = runner.summarize_results(rows, zero_rows, args.top_prompt_lr, prompt_args, pseudo_counts, [])
            stats = pseudo_label_stats(pseudo_counts, confidence)
            summary["prompt_id"] = prompt_id
            summary["prompt_template"] = prompt_template
            summary["pseudo_label_stats"] = stats
            summary["top_prompt_lr"] = args.top_prompt_lr
            summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        final = summary["final"]
        summary_rows.append(
            {
                "prompt_id": prompt_id,
                "prompt_template": prompt_template,
                "prompt_lr": args.top_prompt_lr,
                "zero_shot_accuracy_mean": final["zero_shot_accuracy_mean"],
                "zero_shot_accuracy_std": final["zero_shot_accuracy_std"],
                "pseudo_tuned_accuracy_mean": final["pseudo_tuned_accuracy_mean"],
                "pseudo_tuned_accuracy_std": final["pseudo_tuned_accuracy_std"],
                "tuned_minus_zero": final["pseudo_tuned_accuracy_mean"] - final["zero_shot_accuracy_mean"],
                "pseudo_classes": stats.get("pseudo_classes"),
                "missing_classes": stats.get("missing_classes"),
                "mean_confidence": stats.get("mean_confidence"),
                "p10_confidence": stats.get("p10_confidence"),
                "p90_confidence": stats.get("p90_confidence"),
            }
        )

    write_top_prompt_lr001_summary(args.output_dir / "top_prompt_lr001_summary.csv", summary_rows)
    return summary_rows


def rows_from_summary_csv(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = read_csv_rows(path)
    numeric_fields = {
        "zero_shot_accuracy_mean",
        "zero_shot_accuracy_std",
        "pseudo_tuned_accuracy_mean",
        "pseudo_tuned_accuracy_std",
        "tuned_minus_zero",
        "mean_confidence",
        "p10_confidence",
        "p90_confidence",
    }
    integer_fields = {"pseudo_classes", "missing_classes", "epochs", "samples_per_class", "coop_n_ctx", "neigh_num"}
    parsed = []
    for row in rows:
        new_row: dict[str, Any] = dict(row)
        for field in numeric_fields:
            if field in new_row and new_row[field] not in ("", None):
                new_row[field] = float(new_row[field])
        for field in integer_fields:
            if field in new_row and new_row[field] not in ("", None):
                new_row[field] = int(float(new_row[field]))
        if "prompt_lr" in new_row and new_row["prompt_lr"] not in ("", None):
            new_row["prompt_lr"] = float(new_row["prompt_lr"])
        parsed.append(new_row)
    return parsed


def write_analysis_report(
    path: Path,
    prompt_rows: list[dict[str, Any]],
    args: argparse.Namespace,
    eda_summary: dict[str, Any] | None = None,
    sensitivity_rows: list[dict[str, Any]] | None = None,
    representative_rows: list[dict[str, Any]] | None = None,
    pseudo_quality_summary: dict[str, Any] | None = None,
    significance_rows: list[dict[str, Any]] | None = None,
    top_prompt_lr001_rows: list[dict[str, Any]] | None = None,
) -> None:
    prompt_rows = prompt_rows or []
    sensitivity_rows = sensitivity_rows or []
    representative_rows = representative_rows or []
    significance_rows = significance_rows or []
    top_prompt_lr001_rows = top_prompt_lr001_rows or []

    if prompt_rows:
        best_zero = max(prompt_rows, key=lambda row: row["zero_shot_accuracy_mean"])
        best_tuned = max(prompt_rows, key=lambda row: row["pseudo_tuned_accuracy_mean"])
        worst_coverage = min(prompt_rows, key=lambda row: row["pseudo_classes"])
        prompt_table = "\n".join(
            "| {pid} | `{template}` | {zero:.2f} | {tuned:.2f} | {delta:+.2f} | {classes} | {conf:.3f} |".format(
                pid=row["prompt_id"],
                template=row["prompt_template"] if row["prompt_template"] else "[ClassName]",
                zero=100 * row["zero_shot_accuracy_mean"],
                tuned=100 * row["pseudo_tuned_accuracy_mean"],
                delta=100 * row["tuned_minus_zero"],
                classes=row["pseudo_classes"],
                conf=row["mean_confidence"],
            )
            for row in prompt_rows
        )
        prompt_summary = (
            f"Best zero-shot prompt: `{best_zero['prompt_id']}` with "
            f"`{best_zero['prompt_template'] or '[ClassName]'}`, accuracy "
            f"`{100 * best_zero['zero_shot_accuracy_mean']:.2f}%`.\n\n"
            f"Best pseudo-tuned prompt: `{best_tuned['prompt_id']}` with "
            f"`{best_tuned['prompt_template'] or '[ClassName]'}`, accuracy "
            f"`{100 * best_tuned['pseudo_tuned_accuracy_mean']:.2f}%`.\n\n"
            f"Lowest pseudo-label class coverage: `{worst_coverage['prompt_id']}` covers "
            f"`{worst_coverage['pseudo_classes']}` out of 70 classes."
        )
    else:
        prompt_table = "| n/a | n/a | n/a | n/a | n/a | n/a | n/a |"
        prompt_summary = "Prompt sweep was not run."

    if sensitivity_rows:
        baseline_row = next(row for row in sensitivity_rows if row["config_id"] == "baseline")
        best_sensitivity = max(sensitivity_rows, key=lambda row: row["pseudo_tuned_accuracy_mean"])
        sensitivity_table = "\n".join(
            "| {cid} | {param} | `{value}` | {acc:.2f} | {delta:+.2f} |".format(
                cid=row["config_id"],
                param=row["varied_param"],
                value=row["varied_value"],
                acc=100 * row["pseudo_tuned_accuracy_mean"],
                delta=100 * (row["pseudo_tuned_accuracy_mean"] - baseline_row["pseudo_tuned_accuracy_mean"]),
            )
            for row in sensitivity_rows
        )
        sensitivity_summary = (
            f"Baseline sensitivity accuracy is `{100 * baseline_row['pseudo_tuned_accuracy_mean']:.2f}%`. "
            f"Best sensitivity config is `{best_sensitivity['config_id']}` with "
            f"`{100 * best_sensitivity['pseudo_tuned_accuracy_mean']:.2f}%`."
        )
    else:
        sensitivity_table = "| n/a | n/a | n/a | n/a | n/a |"
        sensitivity_summary = "Sensitivity grid was not run."

    if eda_summary:
        eda_text = f"""
| Metric | Value |
| --- | ---: |
| Nodes | {eda_summary['num_nodes']} |
| Labeled nodes | {eda_summary['num_labeled_nodes']} |
| Classes | {eda_summary['num_classes']} |
| Undirected edge-index entries | {eda_summary['num_edges_undirected_index']} |
| Mean text length | {eda_summary['text_length_mean']:.2f} |
| P95 text length | {eda_summary['text_length_p95']:.2f} |
| Mean degree | {eda_summary['degree_mean']:.2f} |
| P95 degree | {eda_summary['degree_p95']:.2f} |
| Pseudo-label accuracy on labeled nodes | {100 * eda_summary['pseudo_label_accuracy_on_labeled_nodes']:.2f}% |
| Mean pseudo confidence | {eda_summary['pseudo_confidence_mean']:.3f} |
| Mean task tuned-zero delta | {100 * eda_summary['task_accuracy_delta_mean']:+.2f}% |
| Tasks improved after tuning | {eda_summary['task_accuracy_delta_positive_count']} |
| Tasks degraded after tuning | {eda_summary['task_accuracy_delta_negative_count']} |
"""
    else:
        eda_text = "EDA was not run."

    if representative_rows:
        representative_table = "\n".join(
            "| {cat} | {seed} | {task} | {zero:.2f} | {tuned:.2f} | {es_tuned:.2f} | {delta:+.2f} | {ran} | {best} | {best_val:.2f} | `{fig}` |".format(
                cat=row["category"],
                seed=row["seed"],
                task=row["task_id"],
                zero=100 * float(row["zero_shot_accuracy"]),
                tuned=100 * float(row["baseline_tuned_accuracy"]),
                es_tuned=100 * float(row.get("rerun_tuned_accuracy", row["baseline_tuned_accuracy"])),
                delta=100 * float(row["accuracy_delta"]),
                ran=int(float(row.get("epochs_ran", row.get("epochs", args.epochs)))),
                best=int(float(row.get("best_epoch", 0))),
                best_val=100 * float(row.get("best_val_accuracy", float("nan"))),
                fig=row["curve_path"],
            )
            for row in representative_rows
        )
        representative_section = f"""
## Representative Training Curves

The selected tasks cover strong improvement, mild improvement, mild decline, and strong decline under the baseline setting. Curves log pseudo-train loss, pseudo-train accuracy, and validation accuracy by epoch. Early stopping uses validation accuracy with patience `{args.curve_early_stopping_patience}`; test labels are used only once for final evaluation.

| Category | Seed | Task | Zero-shot acc (%) | Baseline tuned acc (%) | Early-stop tuned acc (%) | Baseline delta (%) | Epochs ran | Best epoch | Best val acc (%) | Figure |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
{representative_table}

Files:

- `representative_curves/selected_tasks.csv`
- `representative_curves/curve_<category>_seed*_task*.csv`
- `representative_curves/figures/`
"""
    else:
        representative_section = ""

    if pseudo_quality_summary:
        pseudo_quality_section = f"""
## Pseudo-label Quality

| Metric | Value |
| --- | ---: |
| Labeled nodes evaluated | {int(float(pseudo_quality_summary['num_labeled_nodes']))} |
| Pseudo-label accuracy on labeled nodes | {100 * pseudo_quality_summary['pseudo_label_accuracy_on_labeled_nodes']:.2f}% |
| Macro precision | {100 * pseudo_quality_summary['macro_precision_on_labeled_nodes']:.2f}% |
| Macro recall | {100 * pseudo_quality_summary['macro_recall_on_labeled_nodes']:.2f}% |
| Macro F1 | {100 * pseudo_quality_summary['macro_f1_on_labeled_nodes']:.2f}% |
| Mean confidence, all nodes | {pseudo_quality_summary['mean_confidence_all_nodes']:.3f} |
| Mean confidence, labeled nodes | {pseudo_quality_summary['mean_confidence_labeled_nodes']:.3f} |
| Pseudo-label class coverage | {int(float(pseudo_quality_summary['pseudo_label_class_coverage']))} / {int(float(pseudo_quality_summary['num_classes']))} |
| Missing pseudo-label classes | {int(float(pseudo_quality_summary['missing_pseudo_label_classes']))} |

Files:

- `pseudo_quality/summary.csv`
- `pseudo_quality/per_class_quality.csv`
- `pseudo_quality/figures/pseudo_label_counts_by_class_top25.png`
"""
    else:
        pseudo_quality_section = ""

    if significance_rows:
        significance_table = "\n".join(
            "| {cid} | {n} | {zero:.2f} | {tuned:.2f} | {diff:+.2f} | {wins}/{losses}/{ties} | {tp:.4g} | {wp:.4g} |".format(
                cid=row["comparison_id"],
                n=row["n_tasks"],
                zero=100 * float(row["zero_shot_mean"]),
                tuned=100 * float(row["tuned_mean"]),
                diff=100 * float(row["mean_difference"]),
                wins=row["win_count"],
                losses=row["loss_count"],
                ties=row["tie_count"],
                tp=float(row["paired_t_p_value"]),
                wp=float(row["wilcoxon_p_value"]),
            )
            for row in significance_rows
        )
        significance_notes = []
        for row in significance_rows:
            p_value = float(row["wilcoxon_p_value"])
            verdict = "statistically significant" if np.isfinite(p_value) and p_value < 0.05 else "not statistically significant"
            significance_notes.append(f"- `{row['comparison_id']}` is {verdict} by Wilcoxon at alpha 0.05.")
        significance_section = f"""
## Paired Significance

Task-level paired tests compare accuracy on the same 65 tasks.

| Comparison | Tasks | Zero-shot mean (%) | Tuned mean (%) | Mean diff (%) | W/L/T | Paired t p | Wilcoxon p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{significance_table}

{chr(10).join(significance_notes)}

Files:

- `significance/paired_tests.csv`
- `significance/paired_differences.csv`
- `significance/figures/paired_difference_histogram.png`
"""
    else:
        significance_section = ""

    if top_prompt_lr001_rows:
        best_top_prompt = max(top_prompt_lr001_rows, key=lambda row: row["pseudo_tuned_accuracy_mean"])
        top_prompt_table = "\n".join(
            "| {pid} | `{template}` | {zero:.2f} | {tuned:.2f} | {delta:+.2f} | {classes} |".format(
                pid=row["prompt_id"],
                template=row["prompt_template"] if row["prompt_template"] else "[ClassName]",
                zero=100 * float(row["zero_shot_accuracy_mean"]),
                tuned=100 * float(row["pseudo_tuned_accuracy_mean"]),
                delta=100 * float(row["tuned_minus_zero"]),
                classes=row["pseudo_classes"],
            )
            for row in top_prompt_lr001_rows
        )
        top_prompt_section = f"""
## Top Prompts at lr=0.001

This small follow-up reruns only `label_only`, `a`, and `of` at `prompt_lr={args.top_prompt_lr}`. It answers whether the best default prompt remains strong after changing learning rate, but it is not a full 11-prompt factorial search.

| Prompt id | Template | Zero-shot acc (%) | Pseudo-tuned acc (%) | Tuned - zero (%) | Pseudo classes |
| --- | --- | ---: | ---: | ---: | ---: |
{top_prompt_table}

Best tuned prompt in this 3-prompt lr=0.001 check: `{best_top_prompt['prompt_id']}` with `{100 * best_top_prompt['pseudo_tuned_accuracy_mean']:.2f}%`.

Files:

- `top_prompt_lr001_summary.csv`
- `top_prompt_lr001/<prompt_id>/results_by_task.csv`
"""
    else:
        top_prompt_section = ""

    report = f"""# Prompt Template Analysis

This report contains EDA, prompt-template sweep, and one-at-a-time model-parameter sensitivity.

Baseline tuning parameters:

| Parameter | Value |
| --- | --- |
| Seeds | `{args.seeds}` |
| Samples per class | `{args.samples_per_class}` |
| Epochs | `{args.epochs}` |
| Prompt lr | `{args.prompt_lr}` |
| CoOp context tokens | `{args.coop_n_ctx}` |
| Neighbor texts | `{args.neigh_num}` |

## EDA

{eda_text}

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
{prompt_table}

{prompt_summary}

Prompt figures:

- `figures/prompt_sweep_accuracy.png`
- `figures/prompt_sweep_class_coverage.png`

## Sensitivity Grid

One-at-a-time sensitivity keeps all other parameters at baseline.

| Config | Varied param | Value | Pseudo-tuned acc (%) | Delta vs baseline (%) |
| --- | --- | ---: | ---: | ---: |
{sensitivity_table}

{sensitivity_summary}

Sensitivity figures:

- `figures/sensitivity_accuracy.png`
- `figures/sensitivity_delta_vs_baseline.png`

{representative_section}

{pseudo_quality_section}

{significance_section}

{top_prompt_section}

## Interpretation

The prompt template affects the pseudo labels before prompt tuning. A prompt can improve zero-shot accuracy but still produce noisy support sets for prompt tuning. Use `prompt_sweep_summary.csv` to compare prompt-level means and inspect each `prompt_sweep/<prompt_id>/pseudo_labels.csv` when a prompt has low class coverage or unusually high confidence.

For model parameters, use `sensitivity_summary.csv` for the compact view and each `sensitivity/<config_id>/results_by_task.csv` for task-level behavior.
"""
    path.write_text(report, encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.run_eda:
        eda_summary = run_eda(args)
    elif (args.output_dir / "eda" / "eda_summary.json").exists():
        eda_summary = load_summary(args.output_dir / "eda" / "eda_summary.json")
    else:
        eda_summary = None

    context = None
    needs_context = (
        args.run_prompt_sweep
        or args.run_sensitivity
        or args.run_representative_curves
        or args.run_top_prompt_lr001
    )
    if needs_context:
        context = load_experiment_context(args)

    prompt_rows: list[dict[str, Any]] = []
    if args.run_prompt_sweep:
        prompt_rows = run_prompt_sweep(args, context)
    else:
        prompt_rows = rows_from_summary_csv(args.output_dir / "prompt_sweep_summary.csv")

    sensitivity_rows: list[dict[str, Any]] = []
    if args.run_sensitivity:
        sensitivity_rows = run_sensitivity(args, context)
    else:
        sensitivity_rows = rows_from_summary_csv(args.output_dir / "sensitivity_summary.csv")

    representative_rows: list[dict[str, Any]] = []
    if args.run_representative_curves:
        representative_rows = run_representative_curves(args, context)
    elif (args.output_dir / "representative_curves" / "selected_tasks.csv").exists():
        representative_rows = read_csv_rows(args.output_dir / "representative_curves" / "selected_tasks.csv")

    pseudo_quality_summary: dict[str, Any] | None = None
    if args.run_pseudo_quality:
        pseudo_quality_summary = run_pseudo_quality(args)
    elif (args.output_dir / "pseudo_quality" / "summary.csv").exists():
        rows = read_csv_rows(args.output_dir / "pseudo_quality" / "summary.csv")
        pseudo_quality_summary = {key: float(value) for key, value in rows[0].items()} if rows else None

    significance_rows: list[dict[str, Any]] = []
    if args.run_significance:
        significance_rows = run_significance(args)
    elif (args.output_dir / "significance" / "paired_tests.csv").exists():
        significance_rows = read_csv_rows(args.output_dir / "significance" / "paired_tests.csv")

    top_prompt_lr001_rows: list[dict[str, Any]] = []
    if args.run_top_prompt_lr001:
        top_prompt_lr001_rows = run_top_prompt_lr001(args, context)
    else:
        top_prompt_lr001_rows = rows_from_summary_csv(args.output_dir / "top_prompt_lr001_summary.csv")

    heatmap_paths: dict[str, str] = {}
    if args.run_task_gain_heatmaps:
        heatmap_paths = run_task_gain_heatmaps(args)

    coop_n_ctx_figure_path = ""
    if args.run_coop_n_ctx_figure:
        coop_n_ctx_figure_path = run_coop_n_ctx_figure(args)

    samples_per_class_figure_path = ""
    if args.run_samples_per_class_figure:
        samples_per_class_figure_path = run_samples_per_class_figure(args)

    neigh_num_figure_path = ""
    if args.run_neigh_num_figure:
        neigh_num_figure_path = run_neigh_num_figure(args)

    prompt_lr_figure_path = ""
    if args.run_prompt_lr_figure:
        prompt_lr_figure_path = run_prompt_lr_figure(args)

    write_analysis_report(
        args.output_dir / "analysis_report.md",
        prompt_rows,
        args,
        eda_summary,
        sensitivity_rows,
        representative_rows,
        pseudo_quality_summary,
        significance_rows,
        top_prompt_lr001_rows,
    )

    if prompt_rows:
        best_tuned_prompt = max(prompt_rows, key=lambda row: row["pseudo_tuned_accuracy_mean"])
        print(
            "best pseudo-tuned prompt: "
            f"{best_tuned_prompt['prompt_id']} ({best_tuned_prompt['prompt_template']!r}) "
            f"{100 * best_tuned_prompt['pseudo_tuned_accuracy_mean']:.2f}%"
        )
    if sensitivity_rows:
        best_config = max(sensitivity_rows, key=lambda row: row["pseudo_tuned_accuracy_mean"])
        print(
            "best sensitivity config: "
            f"{best_config['config_id']} "
            f"{100 * best_config['pseudo_tuned_accuracy_mean']:.2f}%"
        )
    if top_prompt_lr001_rows:
        best_top_prompt = max(top_prompt_lr001_rows, key=lambda row: row["pseudo_tuned_accuracy_mean"])
        print(
            "best lr=0.001 prompt among selected prompts: "
            f"{best_top_prompt['prompt_id']} "
            f"{100 * best_top_prompt['pseudo_tuned_accuracy_mean']:.2f}%"
        )
    for label, path in heatmap_paths.items():
        print(f"{label}: {path}")
    if coop_n_ctx_figure_path:
        print(f"coop_n_ctx_figure: {coop_n_ctx_figure_path}")
    if samples_per_class_figure_path:
        print(f"samples_per_class_figure: {samples_per_class_figure_path}")
    if neigh_num_figure_path:
        print(f"neigh_num_figure: {neigh_num_figure_path}")
    if prompt_lr_figure_path:
        print(f"prompt_lr_figure: {prompt_lr_figure_path}")


if __name__ == "__main__":
    main()
