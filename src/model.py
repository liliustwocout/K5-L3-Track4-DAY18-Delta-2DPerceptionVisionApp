"""Image features and inference for KitCheck."""

import json

import numpy as np
from PIL import Image, ImageOps

from dataset import CENTERS, ROOT, SIZE, rows


DEFAULT_MODEL = ROOT / "models" / "kitcheck.json"


def read_tray(path):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        if abs(image.width / image.height - 1.5) > .03 or min(image.size) < 128:
            raise ValueError("Dùng ảnh ngang tỷ lệ 3:2, cạnh ngắn từ 128 px, có đủ sáu ô khay.")
        return image.resize(SIZE, Image.Resampling.LANCZOS)


def features(image):
    gray = np.asarray(image.convert("L"), dtype=np.float64) / 255
    result = []
    for x, y in CENTERS:
        crop = gray[y - 40:y + 40, x - 40:x + 40]
        background = np.median(crop)
        darkness = background - crop
        levels = [np.mean(darkness > value) for value in (.02, .04, .08, .13, .20)]
        quantiles = np.quantile(darkness, [.80, .90, .95, .975, .99])
        contrast = np.abs(darkness)
        local_darkness = darkness.reshape(8, 10, 8, 10).mean(axis=(1, 3))
        texture = []
        for axis in (0, 1):
            grad = np.abs(np.diff(crop, axis=axis))
            texture.extend(np.quantile(grad, [.5, .85, .93, .97, .99]))
            texture.extend(np.mean(grad > value) for value in (.025, .05, .09, .16))
        texture.extend([contrast.std(), np.ptp(local_darkness), np.sum(local_darkness > .08)])
        result.append([*levels, *quantiles, *texture])
    return np.asarray(result)


BASIC_FEATURES = 10


def load_split(root, split):
    samples, labels = [], []
    for path, _, slots in rows(root, split):
        samples.append(features(read_tray(path)))
        labels.extend(slot == "empty" for slot in slots)
    return np.concatenate(samples), np.asarray(labels, dtype=bool)


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -40, 40)))


def scores(samples, checkpoint):
    mean = np.asarray(checkpoint["mean"])
    data = (samples[:, :mean.size] - mean) / np.asarray(checkpoint["scale"])
    return sigmoid(data @ np.asarray(checkpoint["weights"]) + checkpoint["bias"])


def load_model(path):
    return json.loads(path.read_text(encoding="utf-8"))


def metrics(truth, predicted):
    tp = int(np.sum(truth & predicted))
    fp = int(np.sum(~truth & predicted))
    fn = int(np.sum(truth & ~predicted))
    tn = int(np.sum(~truth & ~predicted))
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": tp / max(1, tp + fp), "recall": tp / max(1, tp + fn),
            "fpr": fp / max(1, fp + tn), "f2": 5 * tp / max(1, 5 * tp + 4 * fn + fp),
            "accuracy": (tp + tn) / len(truth)}
