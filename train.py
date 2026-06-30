from __future__ import annotations

import argparse
import os
import pickle
import time

import numpy as np
import torch
import torch.nn as nn

from dataset import (
    DATASET_ROOT,
    FEATURE_COLUMNS,
    IDX_TO_LABEL,
    build_windows,
    create_dataloader,
    describe_arrays,
)
from loso import get_subjects, make_loso_split
from models import MODEL_REGISTRY, build_model
from utils import (
    EarlyStopping,
    compute_metrics,
    ensure_dir,
    format_metrics,
    make_confusion_matrix,
    metrics_to_dict,
    plot_confusion_matrix,
    plot_history,
    plot_roc_curve,
    save_confusion_matrix,
    save_metrics_csv,
    set_seed,
)

try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:
    SummaryWriter = None


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for X, y in loader:
        X = X.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(X)
        loss = criterion(logits, y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        total_loss += loss.item() * y.size(0)
        pred = logits.argmax(dim=1)
        correct += int((pred == y).sum().item())
        total += int(y.size(0))

    return total_loss / max(total, 1), correct / max(total, 1)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total = 0
    all_true, all_pred, all_prob = [], [], []

    for X, y in loader:
        X = X.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(X)
        loss = criterion(logits, y)
        prob = torch.softmax(logits, dim=1)
        pred = logits.argmax(dim=1)

        total_loss += loss.item() * y.size(0)
        total += int(y.size(0))
        all_true.extend(y.cpu().numpy().tolist())
        all_pred.extend(pred.cpu().numpy().tolist())
        all_prob.append(prob.cpu().numpy())

    y_prob = np.concatenate(all_prob, axis=0) if all_prob else None
    metrics = compute_metrics(all_true, all_pred, y_prob)
    return total_loss / max(total, 1), metrics, np.asarray(all_true), np.asarray(all_pred), y_prob


def save_checkpoint(path, model, optimizer, scheduler, scaler, args, model_name, subject, epoch, metrics):
    ensure_dir(os.path.dirname(path))
    torch.save(
        {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
            "scaler": scaler,
            "args": vars(args),
            "model_name": model_name,
            "test_subject": subject,
            "epoch": epoch,
            "metrics": metrics_to_dict(metrics),
            "feature_columns": FEATURE_COLUMNS,
            "idx_to_label": IDX_TO_LABEL,
        },
        path,
    )
    with open(path + ".scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)


def train_one_loso(args, arrays, model_name: str, subject: str, device):
    train_arrays, test_arrays, scaler = make_loso_split(arrays, subject)
    train_loader = create_dataloader(
        train_arrays.X,
        train_arrays.y,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    test_loader = create_dataloader(
        test_arrays.X,
        test_arrays.y,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    model = build_model(model_name, input_size=len(FEATURE_COLUMNS), num_classes=len(IDX_TO_LABEL)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=max(2, args.patience // 3),
    )
    early_stopping = EarlyStopping(patience=args.patience, min_delta=1e-5)

    run_name = f"{model_name}_{subject}_{time.strftime('%Y%m%d_%H%M%S')}"
    writer = None
    if SummaryWriter is not None and args.tensorboard:
        writer = SummaryWriter(log_dir=os.path.join(args.log_dir, "tensorboard", run_name))

    best_metrics = None
    best_epoch = 0
    best_path = os.path.join(args.weights_dir, f"{model_name}_{subject}_best.pt")
    history = []

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_metrics, y_true, y_pred, y_prob = evaluate(model, test_loader, criterion, device)
        scheduler.step(val_metrics.f1)

        row = {
            "model": model_name,
            "test_subject": subject,
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            **metrics_to_dict(val_metrics),
            "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(row)

        if writer is not None:
            writer.add_scalar("Loss/train", train_loss, epoch)
            writer.add_scalar("Loss/val", val_loss, epoch)
            writer.add_scalar("Accuracy/train", train_acc, epoch)
            writer.add_scalar("Accuracy/val", val_metrics.accuracy, epoch)
            writer.add_scalar("F1/val", val_metrics.f1, epoch)
            writer.add_scalar("LR", optimizer.param_groups[0]["lr"], epoch)

        is_best = best_metrics is None or val_metrics.f1 > best_metrics.f1
        if is_best:
            best_metrics = val_metrics
            best_epoch = epoch
            save_checkpoint(best_path, model, optimizer, scheduler, scaler, args, model_name, subject, epoch, val_metrics)
            cm = make_confusion_matrix(y_true, y_pred)
            save_confusion_matrix(
                os.path.join(args.log_dir, "confusion_matrix", f"{model_name}_{subject}.csv"),
                cm,
            )
            plot_confusion_matrix(
                os.path.join(args.log_dir, "confusion_matrix", f"{model_name}_{subject}.png"),
                cm,
            )
            plot_roc_curve(
                os.path.join(args.log_dir, "roc", f"{model_name}_{subject}.png"),
                y_true,
                y_prob,
                num_classes=len(IDX_TO_LABEL),
            )

        if epoch == 1 or epoch % args.print_every == 0 or epoch == args.epochs or is_best:
            marker = "*" if is_best else " "
            print(
                f"{marker} model={model_name:16s} subject={subject:5s} epoch={epoch:03d} "
                f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} {format_metrics(val_metrics)}"
            )

        if early_stopping.step(val_metrics.f1):
            print(f"Early stopping: model={model_name} subject={subject} epoch={epoch}")
            break

    if writer is not None:
        writer.close()

    history_path = os.path.join(args.log_dir, "history", f"{model_name}_{subject}.csv")
    save_metrics_csv(history_path, history)
    plot_history(os.path.join(args.log_dir, "curves", f"{model_name}_{subject}.png"), history)

    result = {
        "model": model_name,
        "test_subject": subject,
        "best_epoch": best_epoch,
        **metrics_to_dict(best_metrics),
        "checkpoint": best_path,
    }
    return result


def parse_args():
    parser = argparse.ArgumentParser(description="Paper-style swimming stroke recognition training.")
    parser.add_argument("--dataset-root", default=DATASET_ROOT)
    parser.add_argument("--model", default="am_dconv_bilstm", choices=[*MODEL_REGISTRY.keys(), "all"])
    parser.add_argument("--test-subject", default=None, help="Example: sub_1. Omit for full LOSO.")
    parser.add_argument("--window-size", type=int, default=50)
    parser.add_argument("--stride", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--print-every", type=int, default=10)
    parser.add_argument("--weights-dir", default="weights")
    parser.add_argument("--log-dir", default="logs")
    parser.add_argument("--tensorboard", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    ensure_dir(args.weights_dir)
    ensure_dir(args.log_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arrays = build_windows(args.dataset_root, args.window_size, args.stride)
    print(f"device={device}")
    print(f"dataset={describe_arrays(arrays)}")

    model_names = list(MODEL_REGISTRY) if args.model == "all" else [args.model]
    subjects = [args.test_subject] if args.test_subject else get_subjects(arrays)
    summary = []

    for model_name in model_names:
        for subject in subjects:
            summary.append(train_one_loso(args, arrays, model_name, subject, device))

    summary_path = os.path.join(args.log_dir, "summary.csv")
    save_metrics_csv(summary_path, summary)

    print("\nFinal summary")
    for row in summary:
        print(
            f"{row['model']:16s} subject={row['test_subject']:5s} "
            f"epoch={row['best_epoch']:03d} acc={row['accuracy']:.4f} "
            f"precision={row['precision']:.4f} recall={row['recall']:.4f} f1={row['f1']:.4f}"
        )
    print(f"\nSaved summary: {summary_path}")


if __name__ == "__main__":
    main()
