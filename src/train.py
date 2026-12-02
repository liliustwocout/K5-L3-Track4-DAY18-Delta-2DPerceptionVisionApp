"""Fit candidate classifiers on train and lock the classifier and threshold on val."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from dataset import ROOT
from model import BASIC_FEATURES, DEFAULT_MODEL, load_split, metrics, scores, sigmoid


def fit(samples, labels, name, log):
    mean = samples.mean(axis=0)
    scale = np.maximum(samples.std(axis=0), 1e-6)
    data = (samples - mean) / scale
    weights = np.zeros(data.shape[1])
    bias = 0.0
    for step in range(1, 601):
        logits = data @ weights + bias
        error = sigmoid(logits) - labels
        weights -= .10 * ((data.T @ error) / len(data) + .005 * weights)
        bias -= .10 * error.mean()
        if step == 1 or step % 25 == 0:
            loss = np.mean(np.logaddexp(0, logits) - labels * logits)
            log.writerow([name, step, f"{loss:.7f}"])
    return {"features": name, "mean": mean.tolist(), "scale": scale.tolist(),
            "weights": weights.tolist(), "bias": float(bias)}


def train(dataset, checkpoint_path, docs):
    started = perf_counter()
    train_x, train_y = load_split(dataset, "train")
    val_x, val_y = load_split(dataset, "val")
    docs.mkdir(parents=True, exist_ok=True)
    candidates = []
    summary = []
    with (docs / "train-log.csv").open("w", newline="", encoding="utf-8") as log_file, \
         (docs / "val-thresholds.csv").open("w", newline="", encoding="utf-8") as val_file:
        log = csv.writer(log_file)
        log.writerow(["features", "step", "train_log_loss"])
        grid = csv.DictWriter(val_file, fieldnames=["features", "threshold", *metrics(val_y, val_y)])
        grid.writeheader()
        for name, count in (("intensity", BASIC_FEATURES), ("intensity_texture", train_x.shape[1])):
            checkpoint = fit(train_x[:, :count], train_y, name, log)
            confidence = scores(val_x, checkpoint)
            configurations = []
            for cutoff in range(10, 91, 5):
                threshold = cutoff / 100
                result = metrics(val_y, confidence >= threshold)
                grid.writerow({"features": name, "threshold": threshold, **result})
                configurations.append((result["f2"], result["recall"], result["precision"], threshold, result))
            f2, recall, precision, threshold, result = max(configurations)
            checkpoint["threshold"] = threshold
            candidates.append(((f2, recall, precision), checkpoint))
            summary.append({"features": name, "threshold": threshold, **result})
    _, winner = max(candidates, key=lambda candidate: candidate[0])
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path.write_text(json.dumps(winner, indent=2) + "\n", encoding="utf-8")
    selection = {"train_slots": len(train_y), "val_slots": len(val_y), "candidates": summary,
                 "selected_features": winner["features"], "selected_threshold": winner["threshold"],
                 "elapsed_seconds": round(perf_counter() - started, 2)}
    (docs / "val-selection.json").write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(selection, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "dataset")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--docs", type=Path, default=ROOT / "docs")
    args = parser.parse_args()
    train(args.dataset, args.model, args.docs)
