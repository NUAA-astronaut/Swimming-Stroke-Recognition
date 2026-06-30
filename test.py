from __future__ import annotations

import argparse
import os

import torch
import torch.nn as nn

from dataset import DATASET_ROOT, FEATURE_COLUMNS, build_windows, create_dataloader
from loso import make_loso_split
from models import build_model
from train import evaluate
from utils import (
    compute_metrics,
    ensure_dir,
    format_metrics,
    make_confusion_matrix,
    metrics_to_dict,
    plot_confusion_matrix,
    plot_roc_curve,
    save_confusion_matrix,
    save_metrics_csv,
)


def load_model_from_checkpoint(path: str, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(
        ckpt["model_name"],
        input_size=len(FEATURE_COLUMNS),
        num_classes=len(ckpt["idx_to_label"]),
    )
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()
    return model, ckpt


def test_checkpoint(args, checkpoint_path: str, device):
    model, ckpt = load_model_from_checkpoint(checkpoint_path, device)
    arrays = build_windows(args.dataset_root, ckpt["args"]["window_size"], ckpt["args"]["stride"])
    _, test_arrays, scaler = make_loso_split(arrays, ckpt["test_subject"])
    test_loader = create_dataloader(test_arrays.X, test_arrays.y, batch_size=args.batch_size, shuffle=False)
    criterion = nn.CrossEntropyLoss()
    loss, metrics, y_true, y_pred, y_prob = evaluate(model, test_loader, criterion, device)

    cm = make_confusion_matrix(y_true, y_pred)
    stem = os.path.splitext(os.path.basename(checkpoint_path))[0]
    save_confusion_matrix(os.path.join(args.output_dir, "confusion_matrix", f"{stem}.csv"), cm)
    plot_confusion_matrix(os.path.join(args.output_dir, "confusion_matrix", f"{stem}.png"), cm)
    plot_roc_curve(os.path.join(args.output_dir, "roc", f"{stem}.png"), y_true, y_prob)

    row = {
        "checkpoint": checkpoint_path,
        "model": ckpt["model_name"],
        "test_subject": ckpt["test_subject"],
        "loss": loss,
        **metrics_to_dict(metrics),
    }
    print(f"{stem}: loss={loss:.4f} {format_metrics(metrics)}")
    return row


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate saved swimming stroke recognition checkpoints.")
    parser.add_argument("--dataset-root", default=DATASET_ROOT)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--weights-dir", default="weights")
    parser.add_argument("--output-dir", default="logs/test")
    parser.add_argument("--batch-size", type=int, default=64)
    return parser.parse_args()


def main():
    args = parse_args()
    ensure_dir(args.output_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.checkpoint:
        checkpoints = [args.checkpoint]
    else:
        checkpoints = [
            os.path.join(args.weights_dir, file_name)
            for file_name in sorted(os.listdir(args.weights_dir))
            if file_name.endswith("_best.pt")
        ]

    rows = [test_checkpoint(args, path, device) for path in checkpoints]
    save_metrics_csv(os.path.join(args.output_dir, "summary.csv"), rows)


if __name__ == "__main__":
    main()
