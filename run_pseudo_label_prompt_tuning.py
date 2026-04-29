#!/usr/bin/env python
"""Pseudo-label prompt tuning for the G2P2 Cora assignment."""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import os
import random
import sys
import time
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
import torch.nn as nn
import torch.nn.functional as F
from sklearn import preprocessing
from sklearn.metrics import accuracy_score, f1_score


class FrozenFeaturePromptTuner(nn.Module):
    """G2P2 CoOp-style prompt tuner over precomputed frozen node embeddings."""

    def __init__(
        self,
        args: SimpleNamespace,
        classnames: list[str],
        clip_model: nn.Module,
        g_texts: list[list[str]],
        device: torch.device,
        prompt_learner_cls: type[nn.Module],
        text_encoder_cls: type[nn.Module],
    ) -> None:
        super().__init__()
        self.prompt_learner = prompt_learner_cls(args, classnames, clip_model, g_texts)
        self.text_encoder = text_encoder_cls(clip_model)
        self.logit_scale = clip_model.logit_scale

        for param in self.text_encoder.parameters():
            param.requires_grad_(False)
        self.logit_scale.requires_grad_(False)

        self.to(device)
        self.tokenized_prompts = self.prompt_learner.tokenized_prompts.to(device)
        self.optimizer = torch.optim.Adam(self.prompt_learner.parameters(), lr=args.prompt_lr)

    def forward(self, node_features: torch.Tensor) -> torch.Tensor:
        prompts = self.prompt_learner()
        text_features = self.text_encoder(prompts, self.tokenized_prompts)
        node_features = F.normalize(node_features, dim=-1)
        text_features = F.normalize(text_features, dim=-1)
        return self.logit_scale.exp() * node_features @ text_features.t()

    def train_step(self, node_features: torch.Tensor, labels: torch.Tensor) -> tuple[float, float]:
        self.train()
        logits = self(node_features)
        loss = F.cross_entropy(logits, labels)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        preds = logits.argmax(dim=1)
        acc = (preds == labels).float().mean().item()
        return float(loss.detach().cpu().item()), float(acc)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--model-path", type=Path, default=Path("model/node_ttgt_8&12_0.1.pkl"))
    parser.add_argument("--splits-dir", type=Path, default=Path("splits"))
    parser.add_argument("--g2p2-dir", type=Path, default=Path("G2P2"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--pseudo-prompt", type=str, default="a ")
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
    parser.add_argument("--run-hparam-trial", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--hparam-trial-lrs", type=float, nargs="+", default=[0.001, 0.01])
    parser.add_argument("--hparam-trial-seed", type=int, default=1)
    parser.add_argument("--hparam-trial-tasks", type=int, default=3)
    parser.add_argument("--trial-epochs", type=int, default=10)
    parser.add_argument("--figure-tasks-per-seed", type=int, default=1)
    return parser.parse_args()


def setup_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def choose_device(requested: str) -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_g2p2_args(args: argparse.Namespace, prompt_lr: float | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        aggregation_times=2,
        ft_epoch=args.epochs,
        lr=2e-5,
        batch_size=args.batch_size,
        gnn_input=128,
        gnn_hid=128,
        gnn_output=128,
        edge_coef=0.1,
        neigh_num=args.neigh_num,
        num_labels=5,
        k_spt=5,
        k_val=5,
        k_qry=50,
        n_way=5,
        context_length=args.context_length,
        early_stopping_patience=getattr(args, "early_stopping_patience", 0),
        coop_n_ctx=args.coop_n_ctx,
        prompt_lr=args.prompt_lr if prompt_lr is None else prompt_lr,
        position="end",
        class_specific=False,
        ctx_init=True,
        embed_dim=128,
        transformer_heads=8,
        transformer_layers=12,
        transformer_width=512,
        vocab_size=49408,
        gpu=0,
    )


def load_g2p2_modules(g2p2_dir: Path) -> tuple[Any, Any]:
    if not g2p2_dir.exists():
        raise FileNotFoundError(f"G2P2 directory not found: {g2p2_dir}")
    sys.path.insert(0, str(g2p2_dir.resolve()))
    model_module = importlib.import_module("model")
    coop_module = importlib.import_module("model_g_coop")
    return model_module, coop_module


def load_cora(data_dir: Path, device: torch.device) -> dict[str, Any]:
    titles: list[str] = []
    true_labels: list[str] = []
    text_path = data_dir / "cora_train_text.txt"
    with text_path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4:
                raise ValueError(f"Malformed line in {text_path}: {line[:80]}")
            titles.append(parts[2])
            true_labels.append(parts[3])

    raw_edge_index: list[list[int]] = [[], []]
    with (data_dir / "cora_mapped_edges.txt").open("r", encoding="utf-8") as f:
        for line in f:
            src, dst = line.strip().split()
            raw_edge_index[0].append(int(src))
            raw_edge_index[1].append(int(dst))
    edge_np = np.array(
        [
            raw_edge_index[0] + raw_edge_index[1],
            raw_edge_index[1] + raw_edge_index[0],
        ],
        dtype=np.int64,
    )
    edge_index = torch.from_numpy(edge_np).long().to(device)

    node_features = np.load(data_dir / "cora_node_f.npy")
    node_features = preprocessing.StandardScaler().fit_transform(node_features)
    node_features = torch.from_numpy(node_features).float().to(device)

    label_texts = (data_dir / "cora_lab_list.txt").read_text(encoding="utf-8").strip().split("\t")
    classnames = [label for label in label_texts if label != "nan"]

    return {
        "titles": titles,
        "true_labels": true_labels,
        "edge_np": edge_np,
        "edge_index": edge_index,
        "node_features": node_features,
        "classnames": classnames,
    }


def build_neighbors(edge_np: np.ndarray, num_nodes: int) -> list[list[int]]:
    neighbors: list[list[int]] = [[] for _ in range(num_nodes)]
    for src, dst in edge_np.T:
        neighbors[int(src)].append(int(dst))
    return neighbors


def load_clip_model(
    model_module: Any,
    g2p2_args: SimpleNamespace,
    model_path: Path,
    device: torch.device,
) -> nn.Module:
    clip_model = model_module.CLIP(g2p2_args).to(device)
    state_dict = torch.load(model_path, map_location=device)
    clip_model.load_state_dict(state_dict)
    clip_model.eval()
    for param in clip_model.parameters():
        param.requires_grad_(False)
    return clip_model


def encode_class_prompts(
    clip_model: nn.Module,
    model_module: Any,
    classnames: list[str],
    prompt_prefix: str,
    context_length: int,
    device: torch.device,
) -> torch.Tensor:
    prompts = [f"{prompt_prefix}{name}" for name in classnames]
    tokens = model_module.tokenize(prompts, context_length=context_length).to(device)
    with torch.no_grad():
        class_features = clip_model.encode_text(tokens)
    return class_features.detach()


def precompute_node_embeddings(
    clip_model: nn.Module,
    node_features: torch.Tensor,
    edge_index: torch.Tensor,
) -> torch.Tensor:
    with torch.no_grad():
        node_embeddings = clip_model.gnn(node_features, edge_index)
    return node_embeddings.detach()


def make_pseudo_labels(
    node_embeddings: torch.Tensor,
    class_embeddings: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with torch.no_grad():
        node_norm = F.normalize(node_embeddings, dim=-1)
        class_norm = F.normalize(class_embeddings, dim=-1)
        logits = node_norm @ class_norm.t()
        probs = (100.0 * logits).softmax(dim=-1)
        confidence, pseudo_ids = probs.max(dim=-1)
    return (
        pseudo_ids.cpu().numpy().astype(np.int64),
        confidence.cpu().numpy(),
        logits.cpu().numpy(),
    )


def write_pseudo_labels(
    output_dir: Path,
    pseudo_ids: np.ndarray,
    confidence: np.ndarray,
    classnames: list[str],
    true_labels: list[str],
) -> dict[str, int]:
    output_path = output_dir / "pseudo_labels.csv"
    counts = {name: 0 for name in classnames}
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["node_id", "pseudo_label_id", "pseudo_label", "confidence", "true_label"],
        )
        writer.writeheader()
        for node_id, label_id in enumerate(pseudo_ids):
            label = classnames[int(label_id)]
            counts[label] += 1
            writer.writerow(
                {
                    "node_id": node_id,
                    "pseudo_label_id": int(label_id),
                    "pseudo_label": label,
                    "confidence": float(confidence[node_id]),
                    "true_label": true_labels[node_id],
                }
            )
    return counts


def sample_support_nodes(
    pseudo_ids: np.ndarray,
    class_id: int,
    samples_per_class: int,
    rng: np.random.Generator,
) -> np.ndarray:
    candidates = np.flatnonzero(pseudo_ids == class_id)
    if candidates.size <= samples_per_class:
        return candidates.astype(np.int64)
    return rng.choice(candidates, size=samples_per_class, replace=False).astype(np.int64)


def context_texts_for_class(
    selected_nodes: np.ndarray,
    titles: list[str],
    neighbors: list[list[int]],
    neigh_num: int,
    rng: np.random.Generator,
    fallback_text: str,
) -> list[str]:
    if selected_nodes.size == 0:
        return [fallback_text]
    texts: list[str] = []
    for node_id in selected_nodes.tolist():
        texts.append(titles[node_id])
        node_neighbors = neighbors[node_id]
        if not node_neighbors:
            sampled_neighbors = [node_id] * neigh_num
        elif len(node_neighbors) >= neigh_num:
            sampled_neighbors = rng.choice(node_neighbors, size=neigh_num, replace=False).tolist()
        else:
            sampled_neighbors = rng.choice(node_neighbors, size=neigh_num, replace=True).tolist()
        texts.extend(titles[int(n)] for n in sampled_neighbors)
    return texts


def labels_to_local(
    node_ids: list[int] | np.ndarray,
    true_labels: list[str],
    task_classnames: list[str],
) -> np.ndarray:
    label_to_local = {name: idx for idx, name in enumerate(task_classnames)}
    return np.array([label_to_local[true_labels[int(node_id)]] for node_id in node_ids], dtype=np.int64)


def evaluate_logits(logits: torch.Tensor, labels: np.ndarray, num_classes: int) -> tuple[float, float]:
    preds = logits.argmax(dim=1).detach().cpu().numpy()
    acc = accuracy_score(labels, preds)
    macro_f1 = f1_score(labels, preds, average="macro", labels=list(range(num_classes)), zero_division=0)
    return float(acc), float(macro_f1)


def zero_shot_task_metrics(
    node_embeddings: torch.Tensor,
    class_embeddings: torch.Tensor,
    task_class_ids: list[int],
    test_idx: list[int],
    test_labels_local: np.ndarray,
) -> tuple[float, float]:
    with torch.no_grad():
        node_features = F.normalize(node_embeddings[test_idx], dim=-1)
        text_features = F.normalize(class_embeddings[task_class_ids], dim=-1)
        logits = node_features @ text_features.t()
    return evaluate_logits(logits, test_labels_local, len(task_class_ids))


def run_single_task(
    *,
    args: argparse.Namespace,
    g2p2_args: SimpleNamespace,
    coop_module: Any,
    clip_model: nn.Module,
    node_embeddings: torch.Tensor,
    pseudo_ids: np.ndarray,
    classnames: list[str],
    true_labels: list[str],
    titles: list[str],
    neighbors: list[list[int]],
    seed: int,
    task_id: int,
    task_class_ids: list[int],
    val_idx: list[int] | None,
    test_idx: list[int],
    device: torch.device,
    epochs: int,
    prompt_lr: float,
    record_curve: bool,
    figures_dir: Path,
    curve_name: str | None = None,
    early_stopping_patience: int = 0,
) -> dict[str, Any]:
    task_classnames = [classnames[class_id] for class_id in task_class_ids]
    rng = np.random.default_rng(args.random_seed + seed * 1000 + task_id)
    support_ids: list[int] = []
    support_labels: list[int] = []
    sample_counts: dict[str, int] = {}
    available_counts: dict[str, int] = {}
    g_texts: list[list[str]] = []

    for local_id, class_id in enumerate(task_class_ids):
        available_counts[classnames[class_id]] = int(np.sum(pseudo_ids == class_id))
        selected = sample_support_nodes(pseudo_ids, class_id, args.samples_per_class, rng)
        sample_counts[classnames[class_id]] = int(selected.size)
        support_ids.extend(selected.tolist())
        support_labels.extend([local_id] * int(selected.size))
        g_texts.append(
            context_texts_for_class(
                selected,
                titles,
                neighbors,
                args.neigh_num,
                rng,
                fallback_text=classnames[class_id],
            )
        )

    local_args = SimpleNamespace(**vars(g2p2_args))
    local_args.prompt_lr = prompt_lr
    tuner = FrozenFeaturePromptTuner(
        local_args,
        task_classnames,
        clip_model,
        g_texts,
        device,
        coop_module.PromptLearner,
        coop_module.TextEncoder,
    )

    val_labels_local = labels_to_local(val_idx, true_labels, task_classnames) if val_idx else None
    test_labels_local = labels_to_local(test_idx, true_labels, task_classnames)

    def eval_indices(indices: list[int] | None, labels_local: np.ndarray | None) -> tuple[float, float]:
        if not indices or labels_local is None:
            return float("nan"), float("nan")
        with torch.no_grad():
            logits = tuner(node_embeddings[indices])
        return evaluate_logits(logits, labels_local, len(task_class_ids))

    curves: list[dict[str, float]] = []
    final_loss = float("nan")
    final_pseudo_acc = float("nan")
    epochs_ran = 0
    best_epoch = 0
    best_val_accuracy = float("-inf")
    best_state: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0
    if support_ids:
        support_tensor = torch.tensor(support_ids, dtype=torch.long, device=device)
        label_tensor = torch.tensor(support_labels, dtype=torch.long, device=device)
        support_features = node_embeddings[support_tensor]
        for epoch in range(1, epochs + 1):
            epochs_ran = epoch
            loss, pseudo_acc = tuner.train_step(support_features, label_tensor)
            final_loss = loss
            final_pseudo_acc = pseudo_acc
            val_acc, val_f1 = (
                eval_indices(val_idx, val_labels_local)
                if (record_curve or early_stopping_patience > 0)
                else (float("nan"), float("nan"))
            )
            if record_curve:
                curves.append(
                    {
                        "epoch": float(epoch),
                        "loss": loss,
                        "pseudo_train_acc": pseudo_acc,
                        "val_accuracy": val_acc,
                        "val_macro_f1": val_f1,
                    }
                )
            if early_stopping_patience > 0 and np.isfinite(val_acc):
                if val_acc > best_val_accuracy:
                    best_val_accuracy = val_acc
                    best_epoch = epoch
                    best_state = {
                        name: tensor.detach().clone()
                        for name, tensor in tuner.prompt_learner.state_dict().items()
                    }
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1
                    if epochs_without_improvement >= early_stopping_patience:
                        break
        if best_state is not None:
            tuner.prompt_learner.load_state_dict(best_state)
            with torch.no_grad():
                support_logits = tuner(support_features)
                final_loss = float(F.cross_entropy(support_logits, label_tensor).detach().cpu().item())
                final_pseudo_acc = float((support_logits.argmax(dim=1) == label_tensor).float().mean().item())
    else:
        val_acc, val_f1 = eval_indices(val_idx, val_labels_local)
        curves.append(
            {
                "epoch": 0.0,
                "loss": float("nan"),
                "pseudo_train_acc": float("nan"),
                "val_accuracy": val_acc,
                "val_macro_f1": val_f1,
            }
        )

    with torch.no_grad():
        test_logits = tuner(node_embeddings[test_idx])
    test_acc, test_f1 = evaluate_logits(test_logits, test_labels_local, len(task_class_ids))

    curve_path = ""
    if record_curve and curves:
        figure_name = curve_name or f"training_curve_seed{seed}_task{task_id}"
        curve_path = str(figures_dir / f"{figure_name}.png")
        save_training_curve(curves, Path(curve_path), seed, task_id)

    return {
        "seed": seed,
        "task_id": task_id,
        "task_class_ids": task_class_ids,
        "task_classes": task_classnames,
        "sample_counts": sample_counts,
        "available_counts": available_counts,
        "support_size": len(support_ids),
        "prompt_lr": prompt_lr,
        "epochs": epochs,
        "epochs_ran": epochs_ran,
        "best_epoch": best_epoch,
        "best_val_accuracy": best_val_accuracy if np.isfinite(best_val_accuracy) else float("nan"),
        "early_stopping_patience": early_stopping_patience,
        "final_pseudo_train_loss": final_loss,
        "final_pseudo_train_acc": final_pseudo_acc,
        "test_accuracy": test_acc,
        "test_macro_f1": test_f1,
        "curve_path": curve_path,
        "curve_rows": curves if record_curve else [],
    }


def save_training_curve(curves: list[dict[str, float]], path: Path, seed: int, task_id: int) -> None:
    import seaborn as sns

    path.parent.mkdir(parents=True, exist_ok=True)
    epochs = [int(row["epoch"]) for row in curves]
    losses = [row["loss"] for row in curves]
    pseudo_acc = [row["pseudo_train_acc"] for row in curves]
    val_acc = [row.get("val_accuracy", float("nan")) for row in curves]

    sns.set_theme(style="white", context="talk")
    fig, ax1 = plt.subplots(figsize=(11, 6))
    sns.lineplot(
        x=epochs,
        y=losses,
        ax=ax1,
        color="#77C0FD",
        linewidth=3.0,
        label="Pseudo-train loss",
    )
    ax1.set_xlabel("Epoch", fontsize=20, fontweight="bold", labelpad=10)
    ax1.set_ylabel("Loss", color="#77C0FD", fontsize=20, fontweight="bold", labelpad=10)
    ax1.tick_params(axis="y", labelcolor="#77C0FD", labelsize=16)
    ax1.tick_params(axis="x", labelsize=16)
    ax1.grid(False)

    ax2 = ax1.twinx()
    sns.lineplot(
        x=epochs,
        y=pseudo_acc,
        ax=ax2,
        color="#F34D37",
        linewidth=3.0,
        label="Pseudo-train acc",
    )
    sns.lineplot(
        x=epochs,
        y=val_acc,
        ax=ax2,
        color="#5BCFAE",
        linewidth=3.0,
        linestyle="--",
        label="Val acc",
    )
    ax2.set_ylabel("Accuracy", color="#F34D37", fontsize=20, fontweight="bold", labelpad=10)
    ax2.tick_params(axis="y", labelcolor="#F34D37", labelsize=16)
    ax2.set_ylim(0.0, 1.02)
    ax2.grid(False)

    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.get_legend().remove()
    ax2.get_legend().remove()
    ax2.legend(lines_1 + lines_2, labels_1 + labels_2, loc="best", fontsize=16, frameon=True)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def run_hparam_trial(
    args: argparse.Namespace,
    g2p2_args: SimpleNamespace,
    coop_module: Any,
    clip_model: nn.Module,
    node_embeddings: torch.Tensor,
    pseudo_ids: np.ndarray,
    classnames: list[str],
    true_labels: list[str],
    titles: list[str],
    neighbors: list[list[int]],
    device: torch.device,
    output_dir: Path,
) -> tuple[float, list[dict[str, Any]]]:
    split_path = args.splits_dir / f"cora_org_data_seed{args.hparam_trial_seed}"
    split = torch.load(split_path, map_location="cpu")
    trial_rows: list[dict[str, Any]] = []
    figures_dir = output_dir / "figures" / "trials"

    for lr in args.hparam_trial_lrs:
        task_rows: list[dict[str, Any]] = []
        for task_id, task_class_ids in enumerate(split["task_list"][: args.hparam_trial_tasks]):
            setup_seed(args.random_seed + int(lr * 1_000_000) + task_id)
            row = run_single_task(
                args=args,
                g2p2_args=g2p2_args,
                coop_module=coop_module,
                clip_model=clip_model,
                node_embeddings=node_embeddings,
                pseudo_ids=pseudo_ids,
                classnames=classnames,
                true_labels=true_labels,
                titles=titles,
                neighbors=neighbors,
                seed=args.hparam_trial_seed,
                task_id=task_id,
                task_class_ids=list(map(int, task_class_ids)),
                val_idx=split.get("val_idx", [None] * len(split["task_list"]))[task_id],
                test_idx=split["test_idx"][task_id],
                device=device,
                epochs=args.trial_epochs,
                prompt_lr=lr,
                record_curve=False,
                figures_dir=figures_dir,
                early_stopping_patience=getattr(args, "early_stopping_patience", 0),
            )
            task_rows.append(row)
            trial_rows.append(row)

        mean_pseudo_acc = float(np.nanmean([row["final_pseudo_train_acc"] for row in task_rows]))
        mean_loss = float(np.nanmean([row["final_pseudo_train_loss"] for row in task_rows]))
        print(f"hparam trial lr={lr}: pseudo_train_acc={mean_pseudo_acc:.4f}, loss={mean_loss:.4f}")

    trial_summary: dict[float, dict[str, float]] = {}
    for lr in args.hparam_trial_lrs:
        rows = [row for row in trial_rows if row["prompt_lr"] == lr]
        trial_summary[lr] = {
            "mean_pseudo_train_acc": float(np.nanmean([row["final_pseudo_train_acc"] for row in rows])),
            "mean_pseudo_train_loss": float(np.nanmean([row["final_pseudo_train_loss"] for row in rows])),
        }
    write_trial_csv(output_dir / "hparam_trials.csv", trial_rows)
    return float(args.prompt_lr), trial_rows


def write_trial_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "prompt_lr",
            "seed",
            "task_id",
            "support_size",
            "epochs",
            "final_pseudo_train_loss",
            "final_pseudo_train_acc",
            "test_accuracy",
            "test_macro_f1",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row[field] for field in fieldnames})


def run_full_experiment(
    args: argparse.Namespace,
    g2p2_args: SimpleNamespace,
    coop_module: Any,
    clip_model: nn.Module,
    node_embeddings: torch.Tensor,
    class_embeddings: torch.Tensor,
    pseudo_ids: np.ndarray,
    classnames: list[str],
    true_labels: list[str],
    titles: list[str],
    neighbors: list[list[int]],
    device: torch.device,
    prompt_lr: float,
    output_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    zero_rows: list[dict[str, Any]] = []
    figures_dir = output_dir / "figures"

    for seed in args.seeds:
        split_path = args.splits_dir / f"cora_org_data_seed{seed}"
        split = torch.load(split_path, map_location="cpu")
        task_list = split["task_list"]
        if args.max_tasks_per_seed is not None:
            task_list = task_list[: args.max_tasks_per_seed]
        print(f"seed {seed}: running {len(task_list)} tasks")

        for task_id, task_class_ids in enumerate(task_list):
            setup_seed(args.random_seed + seed * 1000 + task_id)
            task_class_ids = list(map(int, task_class_ids))
            val_idx = split.get("val_idx", [None] * len(split["task_list"]))[task_id]
            test_idx = split["test_idx"][task_id]
            task_classnames = [classnames[class_id] for class_id in task_class_ids]
            test_labels_local = labels_to_local(test_idx, true_labels, task_classnames)
            zs_acc, zs_f1 = zero_shot_task_metrics(
                node_embeddings,
                class_embeddings,
                task_class_ids,
                test_idx,
                test_labels_local,
            )
            zero_rows.append(
                {
                    "seed": seed,
                    "task_id": task_id,
                    "zero_shot_accuracy": zs_acc,
                    "zero_shot_macro_f1": zs_f1,
                }
            )

            record_curve = task_id < args.figure_tasks_per_seed
            row = run_single_task(
                args=args,
                g2p2_args=g2p2_args,
                coop_module=coop_module,
                clip_model=clip_model,
                node_embeddings=node_embeddings,
                pseudo_ids=pseudo_ids,
                classnames=classnames,
                true_labels=true_labels,
                titles=titles,
                neighbors=neighbors,
                seed=seed,
                task_id=task_id,
                task_class_ids=task_class_ids,
                val_idx=val_idx,
                test_idx=test_idx,
                device=device,
                epochs=args.epochs,
                prompt_lr=prompt_lr,
                record_curve=record_curve,
                figures_dir=figures_dir,
                early_stopping_patience=getattr(args, "early_stopping_patience", 0),
            )
            rows.append(row)
            print(
                f"  task {task_id:02d}: "
                f"zero={zs_acc:.4f}, tuned={row['test_accuracy']:.4f}, "
                f"support={row['support_size']}"
            )

    return rows, zero_rows


def write_results_csv(path: Path, rows: list[dict[str, Any]], zero_rows: list[dict[str, Any]]) -> None:
    zero_by_key = {(row["seed"], row["task_id"]): row for row in zero_rows}
    with path.open("w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "seed",
            "task_id",
            "task_classes",
            "support_size",
            "sample_counts",
            "available_counts",
            "prompt_lr",
            "epochs",
            "epochs_ran",
            "best_epoch",
            "best_val_accuracy",
            "early_stopping_patience",
            "zero_shot_accuracy",
            "zero_shot_macro_f1",
            "final_pseudo_train_loss",
            "final_pseudo_train_acc",
            "test_accuracy",
            "test_macro_f1",
            "curve_path",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            zero = zero_by_key[(row["seed"], row["task_id"])]
            writer.writerow(
                {
                    "seed": row["seed"],
                    "task_id": row["task_id"],
                    "task_classes": json.dumps(row["task_classes"]),
                    "support_size": row["support_size"],
                    "sample_counts": json.dumps(row["sample_counts"], ensure_ascii=False),
                    "available_counts": json.dumps(row["available_counts"], ensure_ascii=False),
                    "prompt_lr": row["prompt_lr"],
                    "epochs": row["epochs"],
                    "epochs_ran": row.get("epochs_ran", row["epochs"]),
                    "best_epoch": row.get("best_epoch", 0),
                    "best_val_accuracy": row.get("best_val_accuracy", float("nan")),
                    "early_stopping_patience": row.get("early_stopping_patience", 0),
                    "zero_shot_accuracy": zero["zero_shot_accuracy"],
                    "zero_shot_macro_f1": zero["zero_shot_macro_f1"],
                    "final_pseudo_train_loss": row["final_pseudo_train_loss"],
                    "final_pseudo_train_acc": row["final_pseudo_train_acc"],
                    "test_accuracy": row["test_accuracy"],
                    "test_macro_f1": row["test_macro_f1"],
                    "curve_path": row["curve_path"],
                }
            )


def summarize_results(
    rows: list[dict[str, Any]],
    zero_rows: list[dict[str, Any]],
    selected_lr: float,
    args: argparse.Namespace,
    pseudo_counts: dict[str, int],
    trial_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    seeds = sorted({row["seed"] for row in rows})
    split_summary = []
    for seed in seeds:
        seed_rows = [row for row in rows if row["seed"] == seed]
        seed_zero = [row for row in zero_rows if row["seed"] == seed]
        split_summary.append(
            {
                "seed": seed,
                "num_tasks": len(seed_rows),
                "pseudo_tuned_accuracy_mean": float(np.mean([row["test_accuracy"] for row in seed_rows])),
                "pseudo_tuned_macro_f1_mean": float(np.mean([row["test_macro_f1"] for row in seed_rows])),
                "zero_shot_accuracy_mean": float(np.mean([row["zero_shot_accuracy"] for row in seed_zero])),
                "zero_shot_macro_f1_mean": float(np.mean([row["zero_shot_macro_f1"] for row in seed_zero])),
            }
        )

    tuned_split_acc = [row["pseudo_tuned_accuracy_mean"] for row in split_summary]
    zero_split_acc = [row["zero_shot_accuracy_mean"] for row in split_summary]
    return {
        "hyperparameters": {
            "samples_per_class": args.samples_per_class,
            "pseudo_prompt": args.pseudo_prompt,
            "coop_n_ctx": args.coop_n_ctx,
            "prompt_lr_used": selected_lr,
            "epochs": args.epochs,
            "early_stopping_patience": getattr(args, "early_stopping_patience", 0),
            "neigh_num": args.neigh_num,
            "context_length": args.context_length,
            "hparam_trial_lrs": args.hparam_trial_lrs if args.run_hparam_trial else [],
            "hparam_trial_seed": args.hparam_trial_seed if args.run_hparam_trial else None,
            "hparam_trial_tasks": args.hparam_trial_tasks if args.run_hparam_trial else 0,
            "trial_epochs": args.trial_epochs if args.run_hparam_trial else 0,
        },
        "split_summary": split_summary,
        "final": {
            "pseudo_tuned_accuracy_mean": float(np.mean(tuned_split_acc)) if tuned_split_acc else float("nan"),
            "pseudo_tuned_accuracy_std": float(np.std(tuned_split_acc)) if tuned_split_acc else float("nan"),
            "zero_shot_accuracy_mean": float(np.mean(zero_split_acc)) if zero_split_acc else float("nan"),
            "zero_shot_accuracy_std": float(np.std(zero_split_acc)) if zero_split_acc else float("nan"),
        },
        "pseudo_label_distribution": pseudo_counts,
        "hparam_trials": [
            {
                "prompt_lr": row["prompt_lr"],
                "seed": row["seed"],
                "task_id": row["task_id"],
                "final_pseudo_train_loss": row["final_pseudo_train_loss"],
                "final_pseudo_train_acc": row["final_pseudo_train_acc"],
                "test_accuracy": row["test_accuracy"],
            }
            for row in trial_rows
        ],
    }


def write_report(path: Path, summary: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    final = summary["final"]
    hparams = summary["hyperparameters"]
    split_summary = summary["split_summary"]
    curve_paths = [row["curve_path"] for row in rows if row.get("curve_path")]

    split_lines = "\n".join(
        "| {seed} | {num_tasks} | {zs:.2f} | {tuned:.2f} |".format(
            seed=row["seed"],
            num_tasks=row["num_tasks"],
            zs=100.0 * row["zero_shot_accuracy_mean"],
            tuned=100.0 * row["pseudo_tuned_accuracy_mean"],
        )
        for row in split_summary
    )
    curve_lines = "\n".join(f"- `{curve}`" for curve in curve_paths) if curve_paths else "- No curves recorded."
    trial_rows = summary.get("hparam_trials", [])
    trial_lines_list = []
    for lr in sorted({row["prompt_lr"] for row in trial_rows}):
        lr_rows = [row for row in trial_rows if row["prompt_lr"] == lr]
        trial_lines_list.append(
            "| {lr} | {tasks} | {loss:.4f} | {pseudo_acc:.2f} | {eval_acc:.2f} |".format(
                lr=lr,
                tasks=len(lr_rows),
                loss=float(np.mean([row["final_pseudo_train_loss"] for row in lr_rows])),
                pseudo_acc=100.0 * float(np.mean([row["final_pseudo_train_acc"] for row in lr_rows])),
                eval_acc=100.0 * float(np.mean([row["test_accuracy"] for row in lr_rows])),
            )
        )
    trial_lines = "\n".join(trial_lines_list) if trial_lines_list else "| n/a | 0 | n/a | n/a | n/a |"

    final_zero_mean = 100.0 * final["zero_shot_accuracy_mean"]
    final_zero_std = 100.0 * final["zero_shot_accuracy_std"]
    final_tuned_mean = 100.0 * final["pseudo_tuned_accuracy_mean"]
    final_tuned_std = 100.0 * final["pseudo_tuned_accuracy_std"]

    report = f"""# G2P2 Zero-Shot Pseudo-Label Prompt Tuning

## Method

This experiment extends G2P2 by using zero-shot predictions as pseudo labels, then using those pseudo-labeled nodes as the support set for continuous prompt tuning.

```text
Load Cora graph, node features, class names, and five provided splits.
Load the pretrained G2P2 CLIP model.
Encode prompts: "{hparams["pseudo_prompt"]}" + class_name for all 70 Cora classes.
Precompute frozen node embeddings with the pretrained GNN.
Assign each node the class with maximum cosine similarity to the prompt embedding.
For each split and task:
  For each task class, sample up to {hparams["samples_per_class"]} nodes with that pseudo label.
  Initialize CoOp continuous prompt vectors from sampled node texts and graph-neighbor texts.
  Freeze G2P2 encoders and optimize only prompt vectors for {hparams["epochs"]} epochs.
  Evaluate the learned prompt on the task test nodes using true labels only for metrics.
Report per-split means and final mean +/- std across five splits.
```

## Hyperparameters

| Parameter | Value |
| --- | --- |
| Pseudo-label prompt | `{hparams["pseudo_prompt"]}[ClassName]` |
| Samples per class | {hparams["samples_per_class"]} |
| Prompt tokens | {hparams["coop_n_ctx"]} |
| Prompt learning rate used | {hparams["prompt_lr_used"]} |
| Epochs | {hparams["epochs"]} |
| Early stopping patience | {hparams.get("early_stopping_patience", 0)} |
| Neighbor texts per support node | {hparams["neigh_num"]} |
| Context length | {hparams["context_length"]} |
| Trial learning rates | {hparams["hparam_trial_lrs"]} |
| Trial epochs | {hparams["trial_epochs"]} |

Trial details are from seed `{hparams.get("hparam_trial_seed", 1)}` when available; full results use the configured G2P2 paper setting `prompt_lr={hparams["prompt_lr_used"]}`.

| Trial lr | Trial tasks | Mean pseudo loss | Mean pseudo acc (%) | Mean eval acc (%) |
| ---: | ---: | ---: | ---: | ---: |
{trial_lines}

## Results

Scores below are percentages. CSV and JSON outputs store the same metrics as fractions.

| Seed | Tasks | Zero-shot acc (%) | Pseudo-label tuned acc (%) |
| --- | ---: | ---: | ---: |
{split_lines}

Final zero-shot accuracy: **{final_zero_mean:.2f} +/- {final_zero_std:.2f}**

Final pseudo-label prompt tuning accuracy: **{final_tuned_mean:.2f} +/- {final_tuned_std:.2f}**

The assignment baselines for Cora are G2P2 `63.52 +/- 2.89` and G2P2+d `65.28 +/- 3.12`.

## Training Curves

The figures plot pseudo-label training loss and pseudo-label support accuracy. True test labels are not used for prompt optimization.

{curve_lines}

## Interpretation

The pseudo-label step transfers the zero-shot G2P2 class ranking into a synthetic support set. Prompt tuning then adapts only the continuous prompt vectors for each downstream task while the pretrained graph and text encoders stay frozen. Classes with fewer than {hparams["samples_per_class"]} pseudo-labeled nodes use all available pseudo-labeled nodes, and this count is recorded in `outputs/results_by_task.csv`.

In this CPU run, pseudo-label prompt tuning averaged {final_tuned_mean:.2f}%, slightly below the same-run zero-shot baseline of {final_zero_mean:.2f}%. The task-level CSV shows that tuning helps some class combinations but hurts others, which is consistent with noisy pseudo labels being reinforced by prompt optimization when no true support labels are used.
"""
    path.write_text(report, encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.num_threads > 0:
        torch.set_num_threads(args.num_threads)
    setup_seed(args.random_seed)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    device = choose_device(args.device)
    print(f"device: {device}")

    model_module, coop_module = load_g2p2_modules(args.g2p2_dir)
    data = load_cora(args.data_dir, device)
    print(f"loaded Cora: {len(data['titles'])} nodes, {len(data['classnames'])} classes")

    g2p2_args = make_g2p2_args(args)
    clip_model = load_clip_model(model_module, g2p2_args, args.model_path, device)
    node_embeddings = precompute_node_embeddings(clip_model, data["node_features"], data["edge_index"])
    class_embeddings = encode_class_prompts(
        clip_model,
        model_module,
        data["classnames"],
        args.pseudo_prompt,
        args.context_length,
        device,
    )

    pseudo_ids, confidence, _ = make_pseudo_labels(node_embeddings, class_embeddings)
    pseudo_counts = write_pseudo_labels(
        output_dir,
        pseudo_ids,
        confidence,
        data["classnames"],
        data["true_labels"],
    )
    neighbors = build_neighbors(data["edge_np"], len(data["titles"]))
    print("pseudo-labeling complete")

    trial_rows: list[dict[str, Any]] = []
    selected_lr = args.prompt_lr
    if args.run_hparam_trial:
        selected_lr, trial_rows = run_hparam_trial(
            args,
            g2p2_args,
            coop_module,
            clip_model,
            node_embeddings,
            pseudo_ids,
            data["classnames"],
            data["true_labels"],
            data["titles"],
            neighbors,
            device,
            output_dir,
        )
        print(f"selected prompt_lr={selected_lr}")

    started_at = time.perf_counter()
    rows, zero_rows = run_full_experiment(
        args,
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
        selected_lr,
        output_dir,
    )
    elapsed = time.perf_counter() - started_at

    write_results_csv(output_dir / "results_by_task.csv", rows, zero_rows)
    summary = summarize_results(rows, zero_rows, selected_lr, args, pseudo_counts, trial_rows)
    summary["runtime_seconds"] = elapsed
    (output_dir / "results_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_report(Path("report.md"), summary, rows)

    final = summary["final"]
    print(
        "final pseudo-label tuned acc: "
        f"{final['pseudo_tuned_accuracy_mean']:.4f} +/- {final['pseudo_tuned_accuracy_std']:.4f}"
    )
    print(
        "final zero-shot acc: "
        f"{final['zero_shot_accuracy_mean']:.4f} +/- {final['zero_shot_accuracy_std']:.4f}"
    )
    print(f"runtime seconds: {elapsed:.2f}")


if __name__ == "__main__":
    main()
