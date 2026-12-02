"""Train baseline and KitCNN candidates on train, and lock model + threshold on val."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from dataset import ROOT
from model import (
    BASELINE_MODEL,
    BASIC_FEATURES,
    CLASSES,
    DEFAULT_MODEL,
    KitCNN,
    binary_metrics,
    decode_predictions,
    load_split_crops,
    load_split_features,
    logreg_scores,
    multiclass_metrics,
    sigmoid,
    tray_metrics,
)


def fit_logreg(samples: np.ndarray, labels: np.ndarray, name: str, log_writer) -> dict:
    """Fit L2-regularized binary logistic regression with full-batch gradient descent."""
    mean = samples.mean(axis=0)
    scale = np.maximum(samples.std(axis=0), 1e-6)
    data = (samples - mean) / scale
    weights = np.zeros(data.shape[1], dtype=np.float64)
    bias = 0.0
    for step in range(1, 601):
        logits = data @ weights + bias
        error = sigmoid(logits) - labels
        weights -= 0.10 * ((data.T @ error) / len(data) + 0.005 * weights)
        bias -= 0.10 * float(error.mean())
        if step == 1 or step % 25 == 0:
            loss = float(np.mean(np.logaddexp(0, logits) - labels * logits))
            log_writer.writerow([name, step, f"{loss:.7f}", "", ""])
    return {
        "kind": "logreg",
        "features": name,
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "weights": weights.tolist(),
        "bias": float(bias),
    }


def augment_batch(batch: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Apply train-only horizontal/vertical flips and mild brightness-contrast jitter."""
    size = batch.shape[0]
    out = batch.clone()
    flip_h = torch.rand(size, generator=generator) < 0.5
    flip_v = torch.rand(size, generator=generator) < 0.5
    if flip_h.any():
        out[flip_h] = out[flip_h].flip(-1)
    if flip_v.any():
        out[flip_v] = out[flip_v].flip(-2)
    gain = 0.85 + 0.30 * torch.rand((size, 1, 1, 1), generator=generator)
    bias = -0.05 + 0.10 * torch.rand((size, 1, 1, 1), generator=generator)
    return (out * gain + bias).clamp(0.0, 1.0)


def fit_cnn(
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    name: str,
    use_aug: bool,
    log_writer,
    epochs: int = 25,
) -> tuple[dict, np.ndarray, int]:
    """Train KitCNN on RGB crops and select the best epoch strictly by validation performance."""
    torch.manual_seed(42)
    np.random.seed(42)
    model = KitCNN(num_classes=len(CLASSES))
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y)),
        batch_size=64,
        shuffle=True,
        generator=torch.Generator().manual_seed(42),
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=4e-3, epochs=epochs, steps_per_epoch=len(loader)
    )
    loss_fn = nn.CrossEntropyLoss()
    aug_gen = torch.Generator().manual_seed(42)
    val_tensor = torch.from_numpy(val_x)
    val_empty = val_y == 0

    best_key = (-1.0, -1.0)
    best_state = None
    best_epoch = 0
    best_val_probs = None

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for bx, by in loader:
            bx_in = augment_batch(bx, aug_gen) if use_aug else bx
            optimizer.zero_grad()
            loss = loss_fn(model(bx_in), by)
            loss.backward()
            optimizer.step()
            scheduler.step()
            total_loss += float(loss.item()) * len(by)

        model.eval()
        with torch.no_grad():
            val_probs = torch.softmax(model(val_tensor), dim=1).numpy()
        pred_empty, pred_cls = decode_predictions(val_probs, 0.50)
        b_metrics = binary_metrics(val_empty, pred_empty)
        cls4_acc = float(np.mean(pred_cls == val_y))
        train_loss = total_loss / len(train_y)
        log_writer.writerow([name, epoch, f"{train_loss:.7f}", f"{b_metrics['f2']:.6f}", f"{cls4_acc:.6f}"])

        key = (round(cls4_acc, 6), round(b_metrics["f2"], 6))
        if key > best_key:
            best_key = key
            best_epoch = epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            best_val_probs = val_probs

    payload = {
        "kind": "cnn",
        "model_name": name,
        "classes": list(CLASSES),
        "use_aug": use_aug,
        "best_epoch": best_epoch,
        "params": sum(p.numel() for p in model.parameters()),
        "state_dict": best_state,
    }
    return payload, best_val_probs, best_epoch


def select_threshold(
    name: str,
    val_y: np.ndarray,
    grid_writer,
    empty_probs: np.ndarray | None = None,
    multiclass_probs: np.ndarray | None = None,
) -> tuple[float, dict]:
    """Sweep thresholds on val, maximizing slot F2 + tray exactness (tie-break toward 0.50)."""
    val_empty = val_y == 0
    best_choice = None
    for cutoff in range(10, 91, 5):
        threshold = cutoff / 100.0
        if multiclass_probs is not None:
            pred_empty, pred_cls = decode_predictions(multiclass_probs, threshold)
            b_res = binary_metrics(val_empty, pred_empty)
            t_res = tray_metrics(val_empty, pred_empty, val_y, pred_cls)
            cls4_acc = float(np.mean(pred_cls == val_y))
        else:
            pred_empty = empty_probs >= threshold
            b_res = binary_metrics(val_empty, pred_empty)
            t_res = tray_metrics(val_empty, pred_empty)
            cls4_acc = None

        row = {
            "model": name,
            "threshold": f"{threshold:.2f}",
            **b_res,
            "false_ready_trays": t_res["false_ready_trays"],
            "false_alert_trays": t_res["false_alert_trays"],
            "exact_slot_match_trays": t_res["exact_slot_match_trays"],
            "cls4_accuracy": "" if cls4_acc is None else f"{cls4_acc:.6f}",
        }
        grid_writer.writerow(row)

        score_key = (
            round(b_res["f2"], 8),
            t_res["exact_slot_match_trays"],
            -t_res["false_alert_trays"],
            round(b_res["recall"], 8),
            round(b_res["precision"], 8),
            -abs(threshold - 0.50),
        )
        summary = {
            "model": name,
            "threshold": threshold,
            **b_res,
            **t_res,
            **({} if cls4_acc is None else {"cls4_accuracy": cls4_acc}),
        }
        if best_choice is None or score_key > best_choice[0]:
            best_choice = (score_key, threshold, summary)

    return best_choice[1], best_choice[2]


def train(dataset: Path, model_path: Path, baseline_path: Path, docs: Path) -> None:
    started = perf_counter()
    train_feat, train_y = load_split_features(dataset, "train")
    val_feat, val_y = load_split_features(dataset, "val")
    train_crops, _ = load_split_crops(dataset, "train")
    val_crops, _ = load_split_crops(dataset, "val")

    train_empty = train_y == 0
    docs.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "model",
        "threshold",
        "tp",
        "fp",
        "fn",
        "tn",
        "precision",
        "recall",
        "fpr",
        "f2",
        "accuracy",
        "false_ready_trays",
        "false_alert_trays",
        "exact_slot_match_trays",
        "cls4_accuracy",
    ]

    summary = []
    logreg_candidates = []
    cnn_candidates = []

    with (docs / "train-log.csv").open("w", newline="", encoding="utf-8") as log_file, \
         (docs / "val-thresholds.csv").open("w", newline="", encoding="utf-8") as val_file:
        log_writer = csv.writer(log_file)
        log_writer.writerow(["model", "step_or_epoch", "train_loss", "val_f2", "val_4cls_acc"])
        grid_writer = csv.DictWriter(val_file, fieldnames=fieldnames)
        grid_writer.writeheader()

        for name, count in (("logreg_intensity", BASIC_FEATURES), ("logreg_intensity_texture", train_feat.shape[1])):
            ckpt = fit_logreg(train_feat[:, :count], train_empty, name, log_writer)
            val_probs = logreg_scores(val_feat, ckpt)
            threshold, res = select_threshold(name, val_y, grid_writer, empty_probs=val_probs)
            ckpt["threshold"] = threshold
            logreg_candidates.append(((res["f2"], res["recall"], res["precision"]), ckpt))
            summary.append(res)

        for name, use_aug in (("cnn_rgb_no_aug", False), ("cnn_rgb_aug", True)):
            ckpt, val_probs, _ = fit_cnn(train_crops, train_y, val_crops, val_y, name, use_aug, log_writer)
            threshold, res = select_threshold(name, val_y, grid_writer, multiclass_probs=val_probs)
            ckpt["threshold"] = threshold
            _, pred_cls = decode_predictions(val_probs, threshold)
            mc = multiclass_metrics(val_y, pred_cls)
            res["macro_f1"] = mc["macro_f1"]
            cnn_candidates.append(((res["f2"], res["cls4_accuracy"], res["exact_slot_match_trays"]), ckpt))
            summary.append(res)

    _, best_baseline = max(logreg_candidates, key=lambda item: item[0])
    _, winner = max(cnn_candidates, key=lambda item: item[0])

    baseline_path.parent.mkdir(parents=True, exist_ok=True)
    baseline_path.write_text(json.dumps(best_baseline, indent=2) + "\n", encoding="utf-8")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(winner, model_path)

    selection = {
        "train_slots": int(len(train_y)),
        "val_slots": int(len(val_y)),
        "candidates": summary,
        "locked_baseline": {
            "model": best_baseline["features"],
            "threshold": best_baseline["threshold"],
            "path": str(baseline_path.relative_to(ROOT)).replace("\\", "/"),
        },
        "selected_model": {
            "model": winner["model_name"],
            "threshold": winner["threshold"],
            "best_epoch": winner["best_epoch"],
            "params": winner["params"],
            "path": str(model_path.relative_to(ROOT)).replace("\\", "/"),
        },
        "elapsed_seconds": round(perf_counter() - started, 2),
    }
    (docs / "val-selection.json").write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(selection, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "dataset")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--baseline", type=Path, default=BASELINE_MODEL)
    parser.add_argument("--docs", type=Path, default=ROOT / "docs")
    args = parser.parse_args()
    train(args.dataset, args.model, args.baseline, args.docs)
