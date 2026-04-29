#!/usr/bin/env python
"""Input-data analysis for the G2P2 pseudo-label assignment.

This entrypoint only reads raw Cora data and split files. It does not load the
pretrained model and does not use pseudo labels.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--splits-dir", type=Path, default=Path("splits"))
    parser.add_argument("--output-dir", type=Path, default=Path("analysis_outputs/input_data"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--top-k", type=int, default=25)
    return parser.parse_args()


def read_cora_records(data_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    text_path = data_dir / "cora_train_text.txt"
    with text_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4:
                raise ValueError(f"Malformed Cora row in {text_path}: {line[:80]}")
            records.append(
                {
                    "node_id": int(parts[0]),
                    "title": parts[1],
                    "text": parts[2],
                    "true_label": parts[3],
                }
            )
    return records


def load_classnames(data_dir: Path) -> list[str]:
    labels = (data_dir / "cora_lab_list.txt").read_text(encoding="utf-8").strip().split("\t")
    return [label for label in labels if label != "nan"]


def load_edges(data_dir: Path) -> np.ndarray:
    srcs: list[int] = []
    dsts: list[int] = []
    with (data_dir / "cora_mapped_edges.txt").open("r", encoding="utf-8") as handle:
        for line in handle:
            src, dst = line.strip().split()
            srcs.append(int(src))
            dsts.append(int(dst))
    return np.array([srcs + dsts, dsts + srcs], dtype=np.int64)


def load_cora(data_dir: Path) -> dict[str, Any]:
    records = read_cora_records(data_dir)
    records = sorted(records, key=lambda row: row["node_id"])
    node_features = np.load(data_dir / "cora_node_f.npy")
    edge_np = load_edges(data_dir)
    return {
        "records": records,
        "titles": [row["text"] for row in records],
        "true_labels": [row["true_label"] for row in records],
        "classnames": load_classnames(data_dir),
        "edge_np": edge_np,
        "node_features": node_features,
    }


def build_neighbors(edge_np: np.ndarray, num_nodes: int) -> list[list[int]]:
    neighbors: list[list[int]] = [[] for _ in range(num_nodes)]
    for src, dst in edge_np.T:
        neighbors[int(src)].append(int(dst))
    return neighbors


def load_splits(splits_dir: Path, seeds: list[int]) -> dict[int, dict[str, Any]]:
    splits: dict[int, dict[str, Any]] = {}
    for seed in seeds:
        split_path = splits_dir / f"cora_org_data_seed{seed}"
        splits[seed] = torch.load(split_path, map_location="cpu")
    return splits


def save_sorted_label_distribution(path: Path, dist_df: pd.DataFrame) -> None:
    import seaborn as sns

    plot_df = dist_df.sort_values("count", ascending=False).reset_index(drop=True)
    plot_df["class_rank"] = plot_df.index + 1
    plot_df["cumulative_percentage"] = plot_df["count"].cumsum() / plot_df["count"].sum() * 100.0

    sns.set_theme(style="white", context="talk")
    fig, ax1 = plt.subplots(figsize=(15, 8))
    sns.barplot(data=plot_df, x="class_rank", y="count", ax=ax1, color="#5BCFAE", edgecolor="#ffffff")
    ax1.set_xlabel("Class rank (sorted by labeled frequency)", fontsize=22)
    ax1.set_ylabel("Number of labeled nodes", fontsize=22)
    ax1.set_xlim(-0.75, len(plot_df) - 0.25)
    ax1.set_xticks([0, 9, 19, 29, 39, 49, 59, 69])
    ax1.set_xticklabels([1, 10, 20, 30, 40, 50, 60, 70])
    ax1.tick_params(axis="both", labelsize=18)
    ax1.grid(False)

    ax2 = ax1.twinx()
    sns.lineplot(
        data=plot_df,
        x=plot_df.index,
        y="cumulative_percentage",
        ax=ax2,
        color="#F34D37",
        linewidth=3.5,
    )
    ax2.set_ylabel("Cumulative percentage (%)", fontsize=22)
    ax2.set_ylim(0, 105)
    ax2.tick_params(axis="y", labelsize=18)
    ax2.grid(False)

    bar_proxy = plt.Rectangle((0, 0), 1, 1, color="#5BCFAE")
    line_proxy = plt.Line2D([0], [0], color="#F34D37", linewidth=3.5)
    ax1.legend(
        [bar_proxy, line_proxy],
        ["Class frequency", "Cumulative percentage"],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.13),
        ncol=2,
        frameon=True,
        fontsize=18,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_hist(path: Path, values: pd.Series, xlabel: str, color: str) -> None:
    import seaborn as sns

    sns.set_theme(style="white", context="talk")
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.histplot(values, bins=40, color=color, ax=ax)
    ax.set_xlabel(xlabel, fontsize=20, fontweight="bold")
    ax.set_ylabel("Count", fontsize=20, fontweight="bold")
    ax.tick_params(axis="both", labelsize=16)
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def analyze_input_data(args: argparse.Namespace) -> dict[str, Any]:
    output_dir = args.output_dir
    figures_dir = output_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    data = load_cora(args.data_dir)
    records = data["records"]
    classnames = data["classnames"]
    true_labels = data["true_labels"]
    edge_np = data["edge_np"]
    node_features = data["node_features"]
    splits = load_splits(args.splits_dir, args.seeds)

    label_counter = Counter(label for label in true_labels if label != "nan")
    label_dist = pd.DataFrame(
        [{"label": label, "count": int(label_counter.get(label, 0))} for label in classnames]
    ).sort_values("count", ascending=False)
    label_dist.to_csv(output_dir / "true_label_distribution.csv", index=False)

    text_lengths = pd.DataFrame(
        [
            {
                "node_id": row["node_id"],
                "title_words": len(row["title"].split()),
                "text_words": len(row["text"].split()),
                "total_words": len(row["title"].split()) + len(row["text"].split()),
                "true_label": row["true_label"],
            }
            for row in records
        ]
    )
    text_lengths.to_csv(output_dir / "text_lengths.csv", index=False)

    degree = np.bincount(edge_np[0], minlength=len(records))
    degree_df = pd.DataFrame(
        {
            "node_id": np.arange(len(records)),
            "degree": degree,
            "true_label": true_labels,
        }
    )
    degree_df.to_csv(output_dir / "graph_degrees.csv", index=False)

    split_rows: list[dict[str, Any]] = []
    split_class_rows: list[dict[str, Any]] = []
    for seed, split in splits.items():
        for task_id, task_classes in enumerate(split["task_list"]):
            class_names = [classnames[int(class_id)] for class_id in task_classes]
            train_idx = list(map(int, split["train_idx"][task_id]))
            val_idx = list(map(int, split["val_idx"][task_id]))
            test_idx = list(map(int, split["test_idx"][task_id]))
            split_rows.append(
                {
                    "seed": seed,
                    "task_id": task_id,
                    "task_classes": json.dumps(class_names, ensure_ascii=False),
                    "train_size": len(train_idx),
                    "val_size": len(val_idx),
                    "test_size": len(test_idx),
                }
            )
            for class_name in class_names:
                split_class_rows.append(
                    {
                        "seed": seed,
                        "task_id": task_id,
                        "class_name": class_name,
                        "train_count": sum(true_labels[idx] == class_name for idx in train_idx),
                        "val_count": sum(true_labels[idx] == class_name for idx in val_idx),
                        "test_count": sum(true_labels[idx] == class_name for idx in test_idx),
                    }
                )
    pd.DataFrame(split_rows).to_csv(output_dir / "split_task_summary.csv", index=False)
    pd.DataFrame(split_class_rows).to_csv(output_dir / "split_task_class_counts.csv", index=False)

    save_sorted_label_distribution(figures_dir / "sorted_true_label_distribution.png", label_dist)
    save_hist(figures_dir / "text_length_distribution.png", text_lengths["total_words"], "Text length (words)", "#77C0FD")
    save_hist(figures_dir / "graph_degree_distribution.png", degree_df["degree"], "Graph degree", "#F34D37")

    summary = {
        "num_nodes": len(records),
        "num_labeled_nodes": int(sum(label != "nan" for label in true_labels)),
        "num_unlabeled_nodes": int(sum(label == "nan" for label in true_labels)),
        "num_classes": len(classnames),
        "num_undirected_edges": int(edge_np.shape[1] // 2),
        "node_feature_shape": list(node_features.shape),
        "text_words_mean": float(text_lengths["total_words"].mean()),
        "text_words_median": float(text_lengths["total_words"].median()),
        "degree_mean": float(degree_df["degree"].mean()),
        "degree_median": float(degree_df["degree"].median()),
        "seeds": args.seeds,
        "tasks_per_seed": {str(seed): int(len(split["task_list"])) for seed, split in splits.items()},
    }
    (output_dir / "input_data_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    args = parse_args()
    summary = analyze_input_data(args)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
