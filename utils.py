from __future__ import annotations

import csv
import os
import random
from dataclasses import asdict, dataclass

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

from dataset import IDX_TO_LABEL


@dataclass
class Metrics:
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float | None = None


class EarlyStopping:
    def __init__(self, patience: int = 20, min_delta: float = 0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.best = -float("inf")
        self.counter = 0

    def step(self, score: float) -> bool:
        if score > self.best + self.min_delta:
            self.best = score
            self.counter = 0
            return False
        self.counter += 1
        return self.counter >= self.patience


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_metrics(y_true, y_pred, y_prob=None) -> Metrics:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    roc_auc = None
    if y_prob is not None:
        try:
            roc_auc = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))
        except ValueError:
            roc_auc = None
    return Metrics(
        accuracy=float(accuracy_score(y_true, y_pred)),
        precision=float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        recall=float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        f1=float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        roc_auc=roc_auc,
    )


def make_confusion_matrix(y_true, y_pred) -> np.ndarray:
    labels = sorted(IDX_TO_LABEL)
    return confusion_matrix(y_true, y_pred, labels=labels)


def save_confusion_matrix(path: str, matrix: np.ndarray) -> None:
    ensure_dir(os.path.dirname(path))
    labels = [IDX_TO_LABEL[i] for i in sorted(IDX_TO_LABEL)]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["true\\pred", *labels])
        for label, row in zip(labels, matrix):
            writer.writerow([label, *row.tolist()])


def plot_confusion_matrix(path: str, matrix: np.ndarray) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return

    ensure_dir(os.path.dirname(path))
    labels = [IDX_TO_LABEL[i] for i in sorted(IDX_TO_LABEL)]
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
    fig.colorbar(image, ax=ax)
    ax.set_xticks(np.arange(len(labels)), labels=labels, rotation=30, ha="right")
    ax.set_yticks(np.arange(len(labels)), labels=labels)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, int(matrix[i, j]), ha="center", va="center", color="black")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_history(path: str, rows: list[dict]) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return

    if not rows:
        return
    ensure_dir(os.path.dirname(path))
    epochs = [row["epoch"] for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs, [row["train_loss"] for row in rows], label="train")
    axes[0].plot(epochs, [row["val_loss"] for row in rows], label="val")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[1].plot(epochs, [row["train_acc"] for row in rows], label="train")
    axes[1].plot(epochs, [row["accuracy"] for row in rows], label="val")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_roc_curve(path: str, y_true, y_prob, num_classes: int = 4) -> None:
    try:
        import matplotlib.pyplot as plt
        from sklearn.metrics import auc
    except Exception:
        return

    if y_prob is None:
        return
    ensure_dir(os.path.dirname(path))
    y_bin = label_binarize(y_true, classes=list(range(num_classes)))
    fig, ax = plt.subplots(figsize=(6, 5))
    for class_idx in range(num_classes):
        fpr, tpr, _ = roc_curve(y_bin[:, class_idx], y_prob[:, class_idx])
        ax.plot(fpr, tpr, label=f"{IDX_TO_LABEL[class_idx]} AUC={auc(fpr, tpr):.3f}")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def save_metrics_csv(path: str, rows: list[dict]) -> None:
    ensure_dir(os.path.dirname(path))
    keys = sorted({key for row in rows for key in row})
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def metrics_to_dict(metrics: Metrics) -> dict:
    return asdict(metrics)


def format_metrics(metrics: Metrics) -> str:
    auc = "nan" if metrics.roc_auc is None else f"{metrics.roc_auc:.4f}"
    return (
        f"acc={metrics.accuracy:.4f} precision={metrics.precision:.4f} "
        f"recall={metrics.recall:.4f} f1={metrics.f1:.4f} auc={auc}"
    )
