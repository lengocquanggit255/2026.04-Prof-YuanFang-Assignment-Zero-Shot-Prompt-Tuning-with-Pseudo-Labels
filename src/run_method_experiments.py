#!/usr/bin/env python
"""Run G2P2 pseudo-label prompt tuning experiments.

This is the only entrypoint that loads the pretrained model. It supports the
baseline assignment run plus prompt-template and one-at-a-time sensitivity
experiments.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import random
import sys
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

from src.analyze_input_data import build_neighbors, load_cora, load_splits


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


class FrozenFeaturePromptTuner(nn.Module):
    """G2P2 CoOp prompt tuner over precomputed frozen node embeddings."""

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
    parser.add_argument("--mode", choices=["baseline", "prompt-sweep", "sensitivity", "representative-curves"], default="baseline")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--model-path", type=Path, default=Path("model/node_ttgt_8&12_0.1.pkl"))
    parser.add_argument("--splits-dir", type=Path, default=Path("splits"))
    parser.add_argument("--g2p2-dir", type=Path, default=Path("G2P2"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--experiments-dir", type=Path, default=Path("analysis_outputs/experiments"))
    parser.add_argument("--baseline-results", type=Path, default=Path("outputs/results_by_task.csv"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--pseudo-prompt", type=str, default="a ")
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
    parser.add_argument("--sensitivity-prompt", type=str, default="a ")
    parser.add_argument("--prompt-lr-grid", type=float, nargs="+", default=[0.001])
    parser.add_argument("--epochs-grid", type=int, nargs="+", default=[10, 30, 50])
    parser.add_argument("--samples-per-class-grid", type=int, nargs="+", default=[50, 100, 200])
    parser.add_argument("--coop-n-ctx-grid", type=int, nargs="+", default=[2, 4, 8])
    parser.add_argument("--neigh-num-grid", type=int, nargs="+", default=[1, 3, 5])
    parser.add_argument("--curve-source-results", type=Path, default=Path("outputs/results_by_task.csv"))
    parser.add_argument("--curve-prompt", type=str, default="a ")
    parser.add_argument("--curve-prompt-lr", type=float, default=0.01)
    parser.add_argument("--curve-early-stopping-patience", type=int, default=10)
    return parser.parse_args()


def setup_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(requested: str) -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_g2p2_args(args: argparse.Namespace | SimpleNamespace, prompt_lr: float | None = None) -> SimpleNamespace:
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
    g2p2_dir = g2p2_dir.resolve()
    if str(g2p2_dir) not in sys.path:
        sys.path.insert(0, str(g2p2_dir))

    model_spec = importlib.util.spec_from_file_location("g2p2_model", g2p2_dir / "model.py")
    coop_spec = importlib.util.spec_from_file_location("g2p2_model_g_coop", g2p2_dir / "model_g_coop.py")
    if model_spec is None or model_spec.loader is None or coop_spec is None or coop_spec.loader is None:
        raise ImportError(f"Could not import G2P2 modules from {g2p2_dir}")
    model_module = importlib.util.module_from_spec(model_spec)
    coop_module = importlib.util.module_from_spec(coop_spec)
    sys.modules[model_spec.name] = model_module
    model_spec.loader.exec_module(model_module)
    sys.modules["model"] = model_module
    sys.modules[coop_spec.name] = coop_module
    coop_spec.loader.exec_module(coop_module)
    return model_module, coop_module


def load_clip_model(model_module: Any, g2p2_args: SimpleNamespace, model_path: Path, device: torch.device) -> nn.Module:
    clip_model = model_module.CLIP(g2p2_args).to(device)
    state_dict = torch.load(model_path, map_location=device)
    clip_model.load_state_dict(state_dict)
    clip_model.eval()
    for param in clip_model.parameters():
        param.requires_grad_(False)
    return clip_model


def load_model_context(args: argparse.Namespace) -> dict[str, Any]:
    if args.num_threads > 0:
        torch.set_num_threads(args.num_threads)
    setup_seed(args.random_seed)
    device = choose_device(args.device)
    model_module, coop_module = load_g2p2_modules(args.g2p2_dir)
    raw_data = load_cora(args.data_dir)
    node_features = preprocessing.StandardScaler().fit_transform(raw_data["node_features"])
    edge_index = torch.from_numpy(raw_data["edge_np"]).long().to(device)
    node_features_ts = torch.from_numpy(node_features).float().to(device)
    g2p2_args = make_g2p2_args(args)
    clip_model = load_clip_model(model_module, g2p2_args, args.model_path, device)
    with torch.no_grad():
        node_embeddings = clip_model.gnn(node_features_ts, edge_index).detach()
    return {
        "device": device,
        "model_module": model_module,
        "coop_module": coop_module,
        "clip_model": clip_model,
        "node_embeddings": node_embeddings,
        "data": {
            **raw_data,
            "edge_index": edge_index,
            "node_features": node_features_ts,
        },
        "neighbors": build_neighbors(raw_data["edge_np"], len(raw_data["titles"])),
        "splits": load_splits(args.splits_dir, args.seeds),
    }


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
        return clip_model.encode_text(tokens).detach()


def make_pseudo_labels(node_embeddings: torch.Tensor, class_embeddings: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    with torch.no_grad():
        node_norm = F.normalize(node_embeddings, dim=-1)
        class_norm = F.normalize(class_embeddings, dim=-1)
        logits = node_norm @ class_norm.t()
        probs = (100.0 * logits).softmax(dim=-1)
        confidence, pseudo_ids = probs.max(dim=-1)
    return pseudo_ids.cpu().numpy().astype(np.int64), confidence.cpu().numpy()


def write_pseudo_labels(
    output_dir: Path,
    pseudo_ids: np.ndarray,
    confidence: np.ndarray,
    classnames: list[str],
    true_labels: list[str],
) -> dict[str, int]:
    output_dir.mkdir(parents=True, exist_ok=True)
    counts = {name: 0 for name in classnames}
    with (output_dir / "pseudo_labels.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["node_id", "pseudo_label_id", "pseudo_label", "confidence", "true_label"])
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


def sample_support_nodes(pseudo_ids: np.ndarray, class_id: int, samples_per_class: int, rng: np.random.Generator) -> np.ndarray:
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
        return [fallback_text] * max(1, neigh_num + 1)
    texts: list[str] = []
    for node_id in selected_nodes:
        node_id = int(node_id)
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


def labels_to_local(node_ids: list[int] | np.ndarray, true_labels: list[str], task_classnames: list[str]) -> np.ndarray:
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


def save_training_curve(curves: list[dict[str, float]], path: Path) -> None:
    import seaborn as sns

    path.parent.mkdir(parents=True, exist_ok=True)
    epochs = [int(row["epoch"]) for row in curves]
    sns.set_theme(style="white", context="talk")
    fig, ax1 = plt.subplots(figsize=(11, 6))
    sns.lineplot(x=epochs, y=[row["loss"] for row in curves], ax=ax1, color="#77C0FD", linewidth=3.0, label="Pseudo-train loss")
    ax1.set_xlabel("Epoch", fontsize=20, fontweight="bold")
    ax1.set_ylabel("Loss", color="#77C0FD", fontsize=20, fontweight="bold")
    ax1.tick_params(axis="y", labelcolor="#77C0FD", labelsize=16)
    ax1.tick_params(axis="x", labelsize=16)
    ax1.grid(False)

    ax2 = ax1.twinx()
    sns.lineplot(x=epochs, y=[row["pseudo_train_acc"] for row in curves], ax=ax2, color="#F34D37", linewidth=3.0, label="Pseudo-train acc")
    sns.lineplot(x=epochs, y=[row.get("val_accuracy", float("nan")) for row in curves], ax=ax2, color="#5BCFAE", linewidth=3.0, linestyle="--", label="Val acc")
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
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def run_single_task(
    *,
    args: SimpleNamespace,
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
    record_curve: bool,
    figures_dir: Path,
    curve_name: str | None = None,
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
    local_args.prompt_lr = args.prompt_lr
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
        for epoch in range(1, args.epochs + 1):
            epochs_ran = epoch
            loss, pseudo_acc = tuner.train_step(support_features, label_tensor)
            final_loss = loss
            final_pseudo_acc = pseudo_acc
            val_acc, val_f1 = (
                eval_indices(val_idx, val_labels_local)
                if (record_curve or args.early_stopping_patience > 0)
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
            if args.early_stopping_patience > 0 and np.isfinite(val_acc):
                if val_acc > best_val_accuracy:
                    best_val_accuracy = val_acc
                    best_epoch = epoch
                    best_state = {name: tensor.detach().clone() for name, tensor in tuner.prompt_learner.state_dict().items()}
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1
                    if epochs_without_improvement >= args.early_stopping_patience:
                        break
        if best_state is not None:
            tuner.prompt_learner.load_state_dict(best_state)
            with torch.no_grad():
                support_logits = tuner(support_features)
                final_loss = float(F.cross_entropy(support_logits, label_tensor).detach().cpu().item())
                final_pseudo_acc = float((support_logits.argmax(dim=1) == label_tensor).float().mean().item())

    with torch.no_grad():
        test_logits = tuner(node_embeddings[test_idx])
    test_acc, test_f1 = evaluate_logits(test_logits, test_labels_local, len(task_class_ids))

    curve_path = ""
    if record_curve and curves:
        figure_name = curve_name or f"training_curve_seed{seed}_task{task_id}"
        curve_path = str(figures_dir / f"{figure_name}.png")
        save_training_curve(curves, Path(curve_path))

    return {
        "seed": seed,
        "task_id": task_id,
        "task_class_ids": task_class_ids,
        "task_classes": task_classnames,
        "sample_counts": sample_counts,
        "available_counts": available_counts,
        "support_size": len(support_ids),
        "prompt_lr": args.prompt_lr,
        "epochs": args.epochs,
        "epochs_ran": epochs_ran,
        "best_epoch": best_epoch,
        "best_val_accuracy": best_val_accuracy if np.isfinite(best_val_accuracy) else float("nan"),
        "early_stopping_patience": args.early_stopping_patience,
        "final_pseudo_train_loss": final_loss,
        "final_pseudo_train_acc": final_pseudo_acc,
        "test_accuracy": test_acc,
        "test_macro_f1": test_f1,
        "curve_path": curve_path,
        "curve_rows": curves,
    }


def write_dict_rows(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def summarize_results(rows: list[dict[str, Any]], pseudo_counts: dict[str, int], args: SimpleNamespace) -> dict[str, Any]:
    def sample_std(values: list[float]) -> float:
        return float(np.std(values, ddof=1)) if len(values) > 1 else 0.0

    split_summary: list[dict[str, Any]] = []
    for seed in sorted({int(row["seed"]) for row in rows}):
        seed_rows = [row for row in rows if int(row["seed"]) == seed]
        split_summary.append(
            {
                "seed": seed,
                "num_tasks": len(seed_rows),
                "pseudo_tuned_accuracy_mean": float(np.mean([row["test_accuracy"] for row in seed_rows])),
                "pseudo_tuned_macro_f1_mean": float(np.mean([row["test_macro_f1"] for row in seed_rows])),
                "zero_shot_accuracy_mean": float(np.mean([row["zero_shot_accuracy"] for row in seed_rows])),
                "zero_shot_macro_f1_mean": float(np.mean([row["zero_shot_macro_f1"] for row in seed_rows])),
            }
        )
    tuned_split = [row["pseudo_tuned_accuracy_mean"] for row in split_summary]
    zero_split = [row["zero_shot_accuracy_mean"] for row in split_summary]
    return {
        "hyperparameters": {
            "samples_per_class": args.samples_per_class,
            "pseudo_prompt": args.pseudo_prompt,
            "coop_n_ctx": args.coop_n_ctx,
            "prompt_lr_used": args.prompt_lr,
            "epochs": args.epochs,
            "early_stopping_patience": args.early_stopping_patience,
            "neigh_num": args.neigh_num,
            "context_length": args.context_length,
            "batch_size": args.batch_size,
        },
        "split_summary": split_summary,
        "final": {
            "pseudo_tuned_accuracy_mean": float(np.mean(tuned_split)),
            "pseudo_tuned_accuracy_std": sample_std(tuned_split),
            "zero_shot_accuracy_mean": float(np.mean(zero_split)),
            "zero_shot_accuracy_std": sample_std(zero_split),
        },
        "pseudo_label_distribution": pseudo_counts,
    }


def run_experiment_config(
    base_args: argparse.Namespace,
    context: dict[str, Any],
    output_dir: Path,
    *,
    pseudo_prompt: str,
    overrides: dict[str, Any] | None = None,
    record_first_task_per_seed: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    values = vars(base_args).copy()
    values["pseudo_prompt"] = pseudo_prompt
    if overrides:
        values.update(overrides)
    args = SimpleNamespace(**values)
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    device = context["device"]
    data = context["data"]
    class_embeddings = encode_class_prompts(
        context["clip_model"],
        context["model_module"],
        data["classnames"],
        pseudo_prompt,
        args.context_length,
        device,
    )
    pseudo_ids, confidence = make_pseudo_labels(context["node_embeddings"], class_embeddings)
    pseudo_counts = write_pseudo_labels(output_dir, pseudo_ids, confidence, data["classnames"], data["true_labels"])

    g2p2_args = make_g2p2_args(args)
    rows: list[dict[str, Any]] = []
    curve_fieldnames = ["epoch", "loss", "pseudo_train_acc", "val_accuracy", "val_macro_f1"]
    for seed in args.seeds:
        split = context["splits"][seed]
        task_items = list(enumerate(split["task_list"]))
        if args.max_tasks_per_seed is not None:
            task_items = task_items[: args.max_tasks_per_seed]
        for task_id, task_class_ids_raw in task_items:
            task_class_ids = list(map(int, task_class_ids_raw))
            task_classnames = [data["classnames"][class_id] for class_id in task_class_ids]
            test_idx = list(map(int, split["test_idx"][task_id]))
            test_labels_local = labels_to_local(test_idx, data["true_labels"], task_classnames)
            zero_acc, zero_f1 = zero_shot_task_metrics(
                context["node_embeddings"], class_embeddings, task_class_ids, test_idx, test_labels_local
            )
            setup_seed(args.random_seed + seed * 1000 + task_id)
            record_curve = bool(record_first_task_per_seed and task_id == 0)
            result = run_single_task(
                args=args,
                g2p2_args=g2p2_args,
                coop_module=context["coop_module"],
                clip_model=context["clip_model"],
                node_embeddings=context["node_embeddings"],
                pseudo_ids=pseudo_ids,
                classnames=data["classnames"],
                true_labels=data["true_labels"],
                titles=data["titles"],
                neighbors=context["neighbors"],
                seed=seed,
                task_id=task_id,
                task_class_ids=task_class_ids,
                val_idx=list(map(int, split["val_idx"][task_id])),
                test_idx=test_idx,
                device=device,
                record_curve=record_curve,
                figures_dir=figures_dir,
            )
            if result["curve_rows"]:
                curve_csv = output_dir / "curves" / f"training_curve_seed{seed}_task{task_id}.csv"
                write_dict_rows(curve_csv, result["curve_rows"], curve_fieldnames)
            result.update({"zero_shot_accuracy": zero_acc, "zero_shot_macro_f1": zero_f1})
            rows.append(result)

    result_fields = [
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
    serializable_rows = []
    for row in rows:
        serializable_rows.append(
            {
                **row,
                "task_classes": json.dumps(row["task_classes"], ensure_ascii=False),
                "sample_counts": json.dumps(row["sample_counts"], ensure_ascii=False),
                "available_counts": json.dumps(row["available_counts"], ensure_ascii=False),
            }
        )
    write_dict_rows(output_dir / "results_by_task.csv", serializable_rows, result_fields)
    summary = summarize_results(rows, pseudo_counts, args)
    (output_dir / "results_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary, rows


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def select_representative_task_rows(task_rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    enriched = []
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


def write_summary_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    write_dict_rows(path, rows)


def run_baseline(args: argparse.Namespace) -> None:
    context = load_model_context(args)
    summary, _ = run_experiment_config(
        args,
        context,
        args.output_dir,
        pseudo_prompt=args.pseudo_prompt,
        record_first_task_per_seed=args.figure_tasks_per_seed > 0,
    )
    print(json.dumps(summary["final"], indent=2))


def run_prompt_sweep(args: argparse.Namespace) -> None:
    unknown = [prompt_id for prompt_id in args.prompt_ids if prompt_id not in PROMPT_TEMPLATES]
    if unknown:
        raise ValueError(f"Unknown prompt ids: {unknown}")
    context = load_model_context(args)
    root = args.experiments_dir / "prompt_sweep"
    rows: list[dict[str, Any]] = []
    for prompt_id in args.prompt_ids:
        prompt = PROMPT_TEMPLATES[prompt_id]
        out_dir = root / prompt_id
        if args.resume and (out_dir / "results_summary.json").exists():
            summary = json.loads((out_dir / "results_summary.json").read_text(encoding="utf-8"))
        else:
            summary, _ = run_experiment_config(args, context, out_dir, pseudo_prompt=prompt)
        rows.append(
            {
                "prompt_id": prompt_id,
                "prompt_template": prompt,
                "zero_shot_accuracy_mean": summary["final"]["zero_shot_accuracy_mean"],
                "zero_shot_accuracy_std": summary["final"]["zero_shot_accuracy_std"],
                "pseudo_tuned_accuracy_mean": summary["final"]["pseudo_tuned_accuracy_mean"],
                "pseudo_tuned_accuracy_std": summary["final"]["pseudo_tuned_accuracy_std"],
                "tuned_minus_zero": summary["final"]["pseudo_tuned_accuracy_mean"] - summary["final"]["zero_shot_accuracy_mean"],
            }
        )
    write_summary_csv(root / "prompt_sweep_summary.csv", rows)
    print(root / "prompt_sweep_summary.csv")


def sensitivity_configs(args: argparse.Namespace) -> list[dict[str, Any]]:
    baseline = {
        "prompt_lr": args.prompt_lr,
        "epochs": args.epochs,
        "samples_per_class": args.samples_per_class,
        "coop_n_ctx": args.coop_n_ctx,
        "neigh_num": args.neigh_num,
    }
    configs: list[dict[str, Any]] = [{"config_id": "baseline", "varied_param": "baseline", "varied_value": "baseline", **baseline}]
    for value in args.prompt_lr_grid:
        if value != args.prompt_lr:
            configs.append({"config_id": f"prompt_lr_{str(value).replace('.', '_')}", "varied_param": "prompt_lr", "varied_value": value, **baseline, "prompt_lr": value})
    for value in args.epochs_grid:
        if value != args.epochs:
            configs.append({"config_id": f"epochs_{value}", "varied_param": "epochs", "varied_value": value, **baseline, "epochs": value})
    for value in args.samples_per_class_grid:
        if value != args.samples_per_class:
            configs.append({"config_id": f"samples_per_class_{value}", "varied_param": "samples_per_class", "varied_value": value, **baseline, "samples_per_class": value})
    for value in args.coop_n_ctx_grid:
        if value != args.coop_n_ctx:
            configs.append({"config_id": f"coop_n_ctx_{value}", "varied_param": "coop_n_ctx", "varied_value": value, **baseline, "coop_n_ctx": value})
    for value in args.neigh_num_grid:
        if value != args.neigh_num:
            configs.append({"config_id": f"neigh_num_{value}", "varied_param": "neigh_num", "varied_value": value, **baseline, "neigh_num": value})
    return configs


def run_sensitivity(args: argparse.Namespace) -> None:
    context = load_model_context(args)
    root = args.experiments_dir / "sensitivity"
    rows: list[dict[str, Any]] = []
    for config in sensitivity_configs(args):
        out_dir = root / config["config_id"]
        overrides = {
            "prompt_lr": config["prompt_lr"],
            "epochs": config["epochs"],
            "samples_per_class": config["samples_per_class"],
            "coop_n_ctx": config["coop_n_ctx"],
            "neigh_num": config["neigh_num"],
        }
        if args.resume and (out_dir / "results_summary.json").exists():
            summary = json.loads((out_dir / "results_summary.json").read_text(encoding="utf-8"))
        else:
            summary, _ = run_experiment_config(args, context, out_dir, pseudo_prompt=args.sensitivity_prompt, overrides=overrides)
        rows.append(
            {
                **config,
                "zero_shot_accuracy_mean": summary["final"]["zero_shot_accuracy_mean"],
                "zero_shot_accuracy_std": summary["final"]["zero_shot_accuracy_std"],
                "pseudo_tuned_accuracy_mean": summary["final"]["pseudo_tuned_accuracy_mean"],
                "pseudo_tuned_accuracy_std": summary["final"]["pseudo_tuned_accuracy_std"],
                "tuned_minus_zero": summary["final"]["pseudo_tuned_accuracy_mean"] - summary["final"]["zero_shot_accuracy_mean"],
            }
        )
    write_summary_csv(root / "sensitivity_summary.csv", rows)
    print(root / "sensitivity_summary.csv")


def run_representative_curves(args: argparse.Namespace) -> None:
    context = load_model_context(args)
    selected = select_representative_task_rows(read_csv_rows(args.curve_source_results))
    root = args.experiments_dir / "representative_curves"
    figures_dir = root / "figures"
    root.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    curve_args = SimpleNamespace(**vars(args))
    curve_args.pseudo_prompt = args.curve_prompt
    curve_args.prompt_lr = args.curve_prompt_lr
    curve_args.early_stopping_patience = args.curve_early_stopping_patience
    curve_args.max_tasks_per_seed = None
    g2p2_args = make_g2p2_args(curve_args)
    data = context["data"]
    class_embeddings = encode_class_prompts(context["clip_model"], context["model_module"], data["classnames"], args.curve_prompt, args.context_length, context["device"])
    pseudo_ids, confidence = make_pseudo_labels(context["node_embeddings"], class_embeddings)
    write_pseudo_labels(root, pseudo_ids, confidence, data["classnames"], data["true_labels"])

    curve_fieldnames = ["epoch", "loss", "pseudo_train_acc", "val_accuracy", "val_macro_f1"]
    output_rows: list[dict[str, Any]] = []
    for row in selected:
        seed = int(row["seed"])
        task_id = int(row["task_id"])
        split = context["splits"][seed]
        task_class_ids = list(map(int, split["task_list"][task_id]))
        curve_name = f"curve_{row['category']}_seed{seed}_task{task_id}"
        setup_seed(args.random_seed + seed * 1000 + task_id)
        result = run_single_task(
            args=curve_args,
            g2p2_args=g2p2_args,
            coop_module=context["coop_module"],
            clip_model=context["clip_model"],
            node_embeddings=context["node_embeddings"],
            pseudo_ids=pseudo_ids,
            classnames=data["classnames"],
            true_labels=data["true_labels"],
            titles=data["titles"],
            neighbors=context["neighbors"],
            seed=seed,
            task_id=task_id,
            task_class_ids=task_class_ids,
            val_idx=list(map(int, split["val_idx"][task_id])),
            test_idx=list(map(int, split["test_idx"][task_id])),
            device=context["device"],
            record_curve=True,
            figures_dir=figures_dir,
            curve_name=curve_name,
        )
        curve_csv = root / f"{curve_name}.csv"
        write_dict_rows(curve_csv, result["curve_rows"], curve_fieldnames)
        output_rows.append(
            {
                **row,
                "curve_prompt": args.curve_prompt,
                "curve_prompt_lr": args.curve_prompt_lr,
                "epochs": args.epochs,
                "epochs_ran": result["epochs_ran"],
                "best_epoch": result["best_epoch"],
                "best_val_accuracy": result["best_val_accuracy"],
                "early_stopping_patience": args.curve_early_stopping_patience,
                "curve_csv": str(curve_csv),
                "curve_path": result["curve_path"],
                "rerun_tuned_accuracy": result["test_accuracy"],
                "rerun_tuned_macro_f1": result["test_macro_f1"],
            }
        )
    write_dict_rows(root / "selected_tasks.csv", output_rows)
    print(root / "selected_tasks.csv")


def main() -> None:
    args = parse_args()
    if args.mode == "baseline":
        run_baseline(args)
    elif args.mode == "prompt-sweep":
        run_prompt_sweep(args)
    elif args.mode == "sensitivity":
        run_sensitivity(args)
    elif args.mode == "representative-curves":
        run_representative_curves(args)
    else:
        raise ValueError(f"Unknown mode: {args.mode}")


if __name__ == "__main__":
    main()
