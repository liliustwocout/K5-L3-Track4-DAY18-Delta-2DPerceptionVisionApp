"""Models, image preprocessing, inference, and metrics for KitCheck."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps

from dataset import CENTERS, ROOT, SIZE, rows, slot_name

CLASSES = ("empty", "washer", "nut", "bolt")
CLASS_TO_IDX = {name: index for index, name in enumerate(CLASSES)}
BASIC_FEATURES = 10

DEFAULT_MODEL = ROOT / "models" / "kitcheck.pt"
BASELINE_MODEL = ROOT / "models" / "baseline_logreg.json"


class KitCNN(nn.Module):
    """Compact 4-class 2D CNN operating on 80x80 RGB slot crops."""

    def __init__(self, num_classes: int = len(CLASSES)) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 12, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(12),
            nn.ReLU(inplace=True),
            nn.Conv2d(12, 24, kernel_size=3, padding=1),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(24, 36, kernel_size=3, padding=1),
            nn.BatchNorm2d(36),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(36, 48, kernel_size=3, padding=1),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.mx = nn.AdaptiveMaxPool2d(1)
        self.head = nn.Sequential(
            nn.Dropout(0.15),
            nn.Linear(96, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features_map = self.stem(x)
        pooled = torch.cat([self.avg(features_map), self.mx(features_map)], dim=1).flatten(1)
        return self.head(pooled)


def read_tray(path: Path | str) -> Image.Image:
    """Load, EXIF-orient, validate 3:2 aspect ratio, and resize a tray image."""
    with Image.open(path) as source:
        return prepare_tray(source)


def prepare_tray(source: Image.Image) -> Image.Image:
    """Validate and resize an already-opened PIL image to canonical tray size."""
    image = ImageOps.exif_transpose(source).convert("RGB")
    if abs(image.width / image.height - 1.5) > 0.03 or min(image.size) < 128:
        raise ValueError("Dùng ảnh ngang tỷ lệ 3:2, cạnh ngắn từ 128 px, có đủ sáu ô khay.")
    return image.resize(SIZE, Image.Resampling.LANCZOS)


def extract_slot_crops(image: Image.Image) -> np.ndarray:
    """Extract normalized (6, 3, 80, 80) CHW float32 crops for slots A1-B3."""
    pixels = np.asarray(image, dtype=np.float32) / 255.0
    crops = [pixels[y - 40 : y + 40, x - 40 : x + 40] for x, y in CENTERS]
    return np.transpose(np.stack(crops, axis=0), (0, 3, 1, 2)).copy()


def features(image: Image.Image) -> np.ndarray:
    """Extract 31 handcrafted grayscale intensity and texture features per slot."""
    gray = np.asarray(image.convert("L"), dtype=np.float64) / 255.0
    result = []
    for x, y in CENTERS:
        crop = gray[y - 40 : y + 40, x - 40 : x + 40]
        background = np.median(crop)
        darkness = background - crop
        levels = [np.mean(darkness > value) for value in (0.02, 0.04, 0.08, 0.13, 0.20)]
        quantiles = np.quantile(darkness, [0.80, 0.90, 0.95, 0.975, 0.99])
        contrast = np.abs(darkness)
        local_darkness = darkness.reshape(8, 10, 8, 10).mean(axis=(1, 3))
        texture = []
        for axis in (0, 1):
            grad = np.abs(np.diff(crop, axis=axis))
            texture.extend(np.quantile(grad, [0.5, 0.85, 0.93, 0.97, 0.99]))
            texture.extend(np.mean(grad > value) for value in (0.025, 0.05, 0.09, 0.16))
        texture.extend([contrast.std(), np.ptp(local_darkness), np.sum(local_darkness > 0.08)])
        result.append([*levels, *quantiles, *texture])
    return np.asarray(result, dtype=np.float64)


def load_split_crops(root: Path, split: str) -> tuple[np.ndarray, np.ndarray]:
    """Load CHW RGB slot crops and 4-class integer labels for a dataset split."""
    samples, labels = [], []
    for path, _, slots in rows(root, split):
        samples.append(extract_slot_crops(read_tray(path)))
        labels.extend(CLASS_TO_IDX[slot] for slot in slots)
    return np.concatenate(samples, axis=0), np.asarray(labels, dtype=np.int64)


def load_split_features(root: Path, split: str) -> tuple[np.ndarray, np.ndarray]:
    """Load handcrafted features and 4-class integer labels for a dataset split."""
    samples, labels = [], []
    for path, _, slots in rows(root, split):
        samples.append(features(read_tray(path)))
        labels.extend(CLASS_TO_IDX[slot] for slot in slots)
    return np.concatenate(samples, axis=0), np.asarray(labels, dtype=np.int64)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def logreg_scores(samples: np.ndarray, checkpoint: dict) -> np.ndarray:
    """Compute P(empty) scores for a logistic regression baseline checkpoint."""
    mean = np.asarray(checkpoint["mean"], dtype=np.float64)
    scale = np.asarray(checkpoint["scale"], dtype=np.float64)
    data = (samples[:, : mean.size] - mean) / scale
    return sigmoid(data @ np.asarray(checkpoint["weights"], dtype=np.float64) + float(checkpoint["bias"]))


def cnn_probabilities(crops: np.ndarray, checkpoint: dict) -> np.ndarray:
    """Run KitCNN forward pass on (N, 3, 80, 80) crops and return (N, 4) probabilities."""
    model = checkpoint["_model"]
    with torch.no_grad():
        logits = model(torch.from_numpy(crops))
        return torch.softmax(logits, dim=1).cpu().numpy()


def load_model(path: Path | str) -> dict:
    """Load either a PyTorch KitCNN (.pt) checkpoint or a baseline JSON checkpoint."""
    path = Path(path)
    if path.suffix.lower() == ".json":
        checkpoint = json.loads(path.read_text(encoding="utf-8"))
        checkpoint.setdefault("kind", "logreg")
        return checkpoint
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model = KitCNN(num_classes=len(payload.get("classes", CLASSES)))
    model.load_state_dict(payload["state_dict"])
    model.eval()
    payload["_model"] = model
    payload.setdefault("kind", "cnn")
    return payload


def predict_tray_slots(image: Image.Image, checkpoint: dict) -> list[dict]:
    """Predict per-slot empty score, empty flag, and part class for a tray image."""
    threshold = float(checkpoint["threshold"])
    if checkpoint.get("kind") == "logreg":
        empty_probs = logreg_scores(features(image), checkpoint)
        readings = []
        for index, score in enumerate(empty_probs):
            score_f = float(score)
            is_empty = score_f >= threshold
            readings.append(
                {
                    "slot": slot_name(index),
                    "empty_score": score_f,
                    "predicted_empty": is_empty,
                    "predicted_class": "empty" if is_empty else "part",
                    "confidence": score_f if is_empty else 1.0 - score_f,
                    "probs": {"empty": score_f},
                }
            )
        return readings

    probs = cnn_probabilities(extract_slot_crops(image), checkpoint)
    classes = tuple(checkpoint.get("classes", CLASSES))
    readings = []
    for index, row in enumerate(probs):
        empty_score = float(row[0])
        is_empty = empty_score >= threshold
        if is_empty:
            pred_cls = "empty"
            conf = empty_score
        else:
            part_idx = 1 + int(np.argmax(row[1:]))
            pred_cls = classes[part_idx]
            conf = float(row[part_idx])
        readings.append(
            {
                "slot": slot_name(index),
                "empty_score": empty_score,
                "predicted_empty": is_empty,
                "predicted_class": pred_cls,
                "confidence": conf,
                "probs": {cls: float(row[i]) for i, cls in enumerate(classes)},
            }
        )
    return readings


def binary_metrics(truth_empty: np.ndarray, pred_empty: np.ndarray) -> dict:
    """Compute slot-level binary empty-detection metrics."""
    tp = int(np.sum(truth_empty & pred_empty))
    fp = int(np.sum(~truth_empty & pred_empty))
    fn = int(np.sum(truth_empty & ~pred_empty))
    tn = int(np.sum(~truth_empty & ~pred_empty))
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn),
        "fpr": fp / max(1, fp + tn),
        "f2": 5 * tp / max(1, 5 * tp + 4 * fn + fp),
        "accuracy": (tp + tn) / len(truth_empty),
    }


def multiclass_metrics(truth_idx: np.ndarray, pred_idx: np.ndarray) -> dict:
    """Compute 4-class accuracy, per-class precision/recall, macro-F1, and confusion matrix."""
    n = len(CLASSES)
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(truth_idx, pred_idx):
        cm[int(t), int(p)] += 1
    per_class = {}
    f1s = []
    for i, name in enumerate(CLASSES):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        f1s.append(f1)
        per_class[name] = {"support": int(cm[i, :].sum()), "precision": prec, "recall": rec, "f1": f1}
    return {
        "cls4_accuracy": float(np.mean(truth_idx == pred_idx)),
        "macro_f1": float(np.mean(f1s)),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def tray_metrics(truth_empty: np.ndarray, pred_empty: np.ndarray, truth_idx: np.ndarray | None = None, pred_idx: np.ndarray | None = None) -> dict:
    """Compute tray-level operational safety and exact-match metrics (6 slots per tray)."""
    t_short = truth_empty.reshape(-1, 6).any(axis=1)
    p_short = pred_empty.reshape(-1, 6).any(axis=1)
    result = {
        "trays": int(len(t_short)),
        "trays_with_missing": int(t_short.sum()),
        "false_ready_trays": int(np.sum(t_short & ~p_short)),
        "complete_trays": int(np.sum(~t_short)),
        "false_alert_trays": int(np.sum(~t_short & p_short)),
        "exact_slot_match_trays": int((truth_empty.reshape(-1, 6) == pred_empty.reshape(-1, 6)).all(axis=1).sum()),
    }
    if truth_idx is not None and pred_idx is not None:
        result["exact_4cls_tray_matches"] = int(
            (truth_idx.reshape(-1, 6) == pred_idx.reshape(-1, 6)).all(axis=1).sum()
        )
    return result


def decode_predictions(probs: np.ndarray, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    """Convert (N, 4) probabilities and empty threshold into (pred_empty, pred_cls_idx)."""
    pred_empty = probs[:, 0] >= threshold
    part_idx = 1 + np.argmax(probs[:, 1:], axis=1)
    pred_idx = np.where(pred_empty, 0, part_idx)
    return pred_empty, pred_idx
