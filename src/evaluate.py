"""Evaluate the locked KitCheck model (and locked baseline) once on the held-out test set."""

from __future__ import annotations

import argparse
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from dataset import CENTERS, ROOT, rows
from model import (
    BASELINE_MODEL,
    CLASSES,
    CLASS_TO_IDX,
    DEFAULT_MODEL,
    binary_metrics,
    load_model,
    multiclass_metrics,
    predict_tray_slots,
    read_tray,
    tray_metrics,
)


def save_error_grid(errors: list[tuple], path: Path) -> None:
    """Save visual grid of all slot-level errors (both empty-slot and part-type mistakes)."""
    if not errors:
        path.unlink(missing_ok=True)
        return
    cols = 4
    board = Image.new("RGB", (768, ((len(errors) + cols - 1) // cols) * 168 + 14), "#edf2ee")
    draw = ImageDraw.Draw(board)
    font = ImageFont.load_default(size=12)
    for index, (image, x, y, name, slot, truth_cls, pred_cls, empty_score, err_tag) in enumerate(errors):
        left, top = 12 + (index % cols) * 192, 10 + (index // cols) * 168
        crop = image.crop((x - 46, y - 44, x + 46, y + 44))
        board.paste(crop.resize((112, 108), Image.Resampling.LANCZOS), (left, top))
        draw.text(
            (left, top + 111),
            f"{name} / {slot}\n{err_tag}: {truth_cls} -> {pred_cls}\np_empty={empty_score:.3f}",
            font=font,
            spacing=2,
            fill="#142822",
        )
    board.save(path)


def save_confusion_matrix(cm: list[list[int]], path: Path) -> None:
    """Render 4-class confusion matrix PNG for visual inspection in REPORT.md."""
    n = len(CLASSES)
    cell = 96
    left_pad, top_pad = 126, 92
    w, h = left_pad + n * cell + 36, top_pad + n * cell + 42
    board = Image.new("RGB", (w, h), "#f4f7f4")
    draw = ImageDraw.Draw(board)
    title_font = ImageFont.load_default(size=18)
    label_font = ImageFont.load_default(size=14)
    val_font = ImageFont.load_default(size=20)
    draw.text((24, 16), "Test Confusion Matrix (4 Classes · 192 Slots)", font=title_font, fill="#142822")
    draw.text((left_pad, 48), "Predicted", font=label_font, fill="#455b53")
    draw.text((20, top_pad - 24), "Truth", font=label_font, fill="#455b53")

    max_val = max(1, max(v for row in cm for v in row))
    for i, name in enumerate(CLASSES):
        draw.text((left_pad + i * cell + 16, top_pad - 24), name, font=label_font, fill="#142822")
        draw.text((24, top_pad + i * cell + 38), name, font=label_font, fill="#142822")
        for j, val in enumerate(cm[i]):
            x0, y0 = left_pad + j * cell, top_pad + i * cell
            intensity = val / max_val
            if i == j:
                fill = (int(220 - 150 * intensity), int(238 - 60 * intensity), int(224 - 130 * intensity))
                ink = "#ffffff" if intensity > 0.55 else "#142822"
            else:
                fill = (247, int(235 - 110 * intensity), int(232 - 110 * intensity)) if val > 0 else (255, 255, 255)
                ink = "#8f2018" if val > 0 else "#8aa096"
            draw.rectangle((x0 + 2, y0 + 2, x0 + cell - 2, y0 + cell - 2), fill=fill, outline="#cfd9d3", width=2)
            draw.text((x0 + cell // 2 - (10 if val >= 10 else 5), y0 + cell // 2 - 11), str(val), font=val_font, fill=ink)
    board.save(path)


def run_split_eval(dataset: Path, model_path: Path) -> tuple[dict, list[dict], list[tuple]]:
    checkpoint = load_model(model_path)
    is_cnn = checkpoint.get("kind") != "logreg"
    truth_empty, pred_empty = [], []
    truth_idx, pred_idx = [], []
    rows_out = []
    errors = []
    sources = set()

    for path, source, labels in rows(dataset, "test"):
        image = read_tray(path)
        sources.add(source)
        readings = predict_tray_slots(image, checkpoint)
        for (x, y), truth_cls, reading in zip(CENTERS, labels, readings):
            expected_empty = truth_cls == "empty"
            p_empty = reading["predicted_empty"]
            p_cls = reading["predicted_class"]
            truth_empty.append(expected_empty)
            pred_empty.append(p_empty)
            truth_idx.append(CLASS_TO_IDX[truth_cls])
            if is_cnn:
                pred_idx.append(CLASS_TO_IDX[p_cls])

            bin_err = "" if expected_empty == p_empty else ("FN" if expected_empty else "FP")
            cls_err = bin_err if bin_err else ("CLS" if is_cnn and truth_cls != p_cls else "")
            rows_out.append(
                {
                    "image": path.name,
                    "source": source,
                    "slot": reading["slot"],
                    "truth_label": truth_cls,
                    "empty_score": f"{reading['empty_score']:.8f}",
                    "predicted_empty": int(p_empty),
                    "predicted_class": p_cls,
                    "class_confidence": f"{reading['confidence']:.6f}",
                    "binary_error": bin_err,
                    "slot_error": cls_err,
                }
            )
            if cls_err:
                errors.append((image, x, y, path.stem, reading["slot"], truth_cls, p_cls, reading["empty_score"], cls_err))

    t_empty_arr = np.asarray(truth_empty, dtype=bool)
    p_empty_arr = np.asarray(pred_empty, dtype=bool)
    t_idx_arr = np.asarray(truth_idx, dtype=np.int64)
    p_idx_arr = np.asarray(pred_idx, dtype=np.int64) if is_cnn else None

    b_res = binary_metrics(t_empty_arr, p_empty_arr)
    t_res = tray_metrics(t_empty_arr, p_empty_arr, t_idx_arr if is_cnn else None, p_idx_arr)
    mc_res = multiclass_metrics(t_idx_arr, p_idx_arr) if is_cnn else None

    summary = {
        "checkpoint_sha256": sha256(model_path.read_bytes()).hexdigest(),
        "model": checkpoint.get("model_name", checkpoint.get("features", "unknown")),
        "threshold": float(checkpoint["threshold"]),
        "sources": len(sources),
        "slots": len(t_empty_arr),
        **b_res,
        **t_res,
        **(mc_res if mc_res else {}),
    }
    return summary, rows_out, errors


def evaluate(dataset: Path, model_path: Path, baseline_path: Path | None, docs: Path) -> None:
    docs.mkdir(parents=True, exist_ok=True)
    error_folder = docs / "errors"
    error_folder.mkdir(exist_ok=True)

    summary, rows_out, errors = run_split_eval(dataset, model_path)
    errors.sort(key=lambda e: (e[-1] == "CLS", e[-1] != "FN", e[3], e[4]))
    save_error_grid(errors, error_folder / "all-test-errors.png")
    if "confusion_matrix" in summary:
        save_confusion_matrix(summary["confusion_matrix"], error_folder / "confusion-matrix.png")

    with (docs / "test-predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        fieldnames = list(rows_out[0].keys())
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows_out)

    scalar_keys = [
        "checkpoint_sha256",
        "model",
        "threshold",
        "sources",
        "trays",
        "slots",
        "tp",
        "fp",
        "fn",
        "tn",
        "precision",
        "recall",
        "fpr",
        "f2",
        "accuracy",
        "cls4_accuracy",
        "macro_f1",
        "trays_with_missing",
        "false_ready_trays",
        "complete_trays",
        "false_alert_trays",
        "exact_slot_match_trays",
        "exact_4cls_tray_matches",
    ]
    lines = []
    for key in scalar_keys:
        if key not in summary:
            continue
        val = summary[key]
        if key == "threshold":
            lines.append(f"{key}={val:.2f}")
        elif isinstance(val, float):
            lines.append(f"{key}={val:.6f}")
        else:
            lines.append(f"{key}={val}")
    if "per_class" in summary:
        for cls_name, stats in summary["per_class"].items():
            lines.append(
                f"class_{cls_name}=support:{stats['support']},prec:{stats['precision']:.4f},"
                f"rec:{stats['recall']:.4f},f1:{stats['f1']:.4f}"
            )
    output = "\n".join(lines) + "\n"
    (docs / "test-metrics.txt").write_text(output, encoding="utf-8")
    print(output, end="")

    if baseline_path and baseline_path.exists():
        base_summary, _, _ = run_split_eval(dataset, baseline_path)
        comp_fields = [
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
            "cls4_accuracy",
            "false_ready_trays",
            "false_alert_trays",
            "exact_slot_match_trays",
        ]
        with (docs / "test-comparison.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=comp_fields)
            writer.writeheader()
            for item in (base_summary, summary):
                writer.writerow({k: item.get(k, "") for k in comp_fields})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "dataset")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--baseline", type=Path, default=BASELINE_MODEL)
    parser.add_argument("--docs", type=Path, default=ROOT / "docs")
    args = parser.parse_args()
    evaluate(args.dataset, args.model, args.baseline, args.docs)
