"""Evaluate the locked model on test and record all slot-level mistakes."""

import argparse
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from app import inspect
from dataset import CENTERS, ROOT, rows
from model import DEFAULT_MODEL, load_model, metrics, read_tray


def save_error_grid(errors, path):
    if not errors:
        path.unlink(missing_ok=True)
        return
    board = Image.new("RGB", (768, ((len(errors) + 3) // 4) * 162 + 14), "#edf2ee")
    draw = ImageDraw.Draw(board)
    font = ImageFont.load_default(size=13)
    for index, (image, x, y, name, slot, label, score, error) in enumerate(errors):
        left, top = 12 + index % 4 * 192, 10 + index // 4 * 162
        crop = image.crop((x - 46, y - 44, x + 46, y + 44))
        board.paste(crop.resize((112, 108), Image.Resampling.LANCZOS), (left, top))
        draw.text((left, top + 111), f"{name} / {slot}\n{error} · {label} · {score:.3f}",
                  font=font, spacing=2, fill="#142822")
    board.save(path)


def evaluate(dataset, model_path, docs):
    checkpoint = load_model(model_path)
    errors = []
    truth, predictions = [], []
    sources = set()
    docs.mkdir(parents=True, exist_ok=True)
    error_folder = docs / "errors"
    error_folder.mkdir(exist_ok=True)
    with (docs / "test-predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image", "source", "slot", "label", "empty_score", "predicted_empty", "error"])
        for path, source, labels in rows(dataset, "test"):
            image = read_tray(path)
            sources.add(source)
            for (x, y), label, (slot, score, predicted) in zip(CENTERS, labels, inspect(image, checkpoint)):
                expected = label == "empty"
                truth.append(expected)
                predictions.append(predicted)
                mistake = "" if expected == predicted else ("FN" if expected else "FP")
                writer.writerow([path.name, source, slot, label, f"{score:.8f}", int(predicted), mistake])
                if mistake:
                    errors.append((image, x, y, path.stem, slot, label, score, mistake))
    errors.sort(key=lambda error: (error[-1] != "FN", error[3], error[4]))
    save_error_grid(errors, error_folder / "all-test-errors.png")
    actual, predicted = np.asarray(truth), np.asarray(predictions)
    actual_short = actual.reshape(-1, 6).any(axis=1)
    flagged_short = predicted.reshape(-1, 6).any(axis=1)
    result = metrics(actual, predicted)
    source_count, tray_count = len(sources), len(actual_short)
    lines = [f"checkpoint_sha256={sha256(model_path.read_bytes()).hexdigest()}",
             f"features={checkpoint['features']}", f"threshold={checkpoint['threshold']:.2f}",
             f"sources={source_count}", f"trays={tray_count}", f"slots={len(actual)}", "positive=empty"]
    lines.extend(f"{key}={val:.6f}" if isinstance(val, float) else f"{key}={val}" for key, val in result.items())
    lines.extend([f"trays_with_missing={actual_short.sum()}",
                  f"false_ready_trays={(actual_short & ~flagged_short).sum()}",
                  f"complete_trays={sum(~actual_short)}", f"false_alert_trays={sum(~actual_short & flagged_short)}",
                  f"exact_slot_match_trays={(actual.reshape(-1, 6) == predicted.reshape(-1, 6)).all(axis=1).sum()}"])
    output = "\n".join(lines) + "\n"
    (docs / "test-metrics.txt").write_text(output, encoding="utf-8")
    print(output, end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "dataset")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--docs", type=Path, default=ROOT / "docs")
    args = parser.parse_args()
    evaluate(args.dataset, args.model, args.docs)
