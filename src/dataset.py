"""Render independent synthetic capture sessions for a fixed 2×3 parts tray."""

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


ROOT = Path(__file__).resolve().parents[1]
SIZE = (384, 256)
CENTERS = [(x, y) for y in (68, 188) for x in (64, 192, 320)]
SPLITS = {"train": (101, 16, 20), "val": (201, 5, 16), "test": (301, 4, 8)}
PARTS = ("washer", "nut", "bolt")
PALETTES = [(165, 169, 154), (182, 159, 128), (145, 162, 170), (171, 151, 158)]


def slot_name(index):
    return f"{'AB'[index // 3]}{index % 3 + 1}"


def draw_part(image, kind, x, y, size, angle, shade, muted):
    sprite = Image.new("RGBA", (64, 64))
    draw = ImageDraw.Draw(sprite)
    r = size
    light = tuple(min(255, v + 38) for v in shade)
    dark = tuple(max(0, v - (16 if muted else 44)) for v in shade)
    box = (32 - r, 32 - r, 32 + r, 32 + r)
    if kind == "washer":
        draw.ellipse(box, fill=shade, outline=dark, width=2)
        draw.arc(box, 195, 330, fill=light, width=2)
    elif kind == "nut":
        points = [(32 + r * np.cos(a), 32 + r * np.sin(a)) for a in np.arange(6) * np.pi / 3]
        draw.polygon(points, fill=shade, outline=dark, width=2)
        draw.line(points[3:6], fill=light, width=2)
    else:
        draw.rounded_rectangle((28, 29 - r, 36, 33 + r), radius=2, fill=shade, outline=dark)
        draw.rounded_rectangle((24, 27 - r, 40, 34 - r), radius=2, fill=shade, outline=dark)
        for thread in range(35 - r, 32 + r, 3):
            draw.line((29, thread, 35, thread - 1), fill=light)
    if kind != "bolt":
        hole = max(3, r // 2)
        draw.ellipse((32 - hole, 32 - hole, 32 + hole, 32 + hole), fill=(0, 0, 0, 0))
        draw.arc((32 - hole, 32 - hole, 32 + hole, 32 + hole), 0, 180, fill=dark, width=2)
    sprite = sprite.rotate(angle, resample=Image.Resampling.BICUBIC)
    image.paste(sprite, (x - 32, y - 32), sprite)


def render_tray(rng, scene, labels):
    palette, direction, blur, noise, clutter = scene
    image = Image.new("RGB", SIZE, tuple(int(v * .57) for v in palette))
    draw = ImageDraw.Draw(image)
    for (cx, cy), kind in zip(CENTERS, labels):
        cx, cy = cx + int(rng.integers(-3, 4)), cy + int(rng.integers(-3, 4))
        box = (cx - 51, cy - 49, cx + 51, cy + 49)
        fill = tuple(int(v * rng.uniform(.86, 1.08)) for v in palette)
        draw.rounded_rectangle(box, 13, fill=fill, outline=tuple(int(v * .65) for v in fill), width=3)
        draw.line((cx - 31, cy + 39, cx + 31, cy + 39), fill=tuple(int(v * .81) for v in fill), width=2)
        if rng.random() < clutter:
            mx, my = cx + int(rng.integers(-21, 22)), cy + int(rng.integers(-17, 18))
            radius = int(rng.integers(6, 13))
            mark = tuple(int(v * rng.uniform(.49, .76)) for v in fill)
            if rng.random() < .65:
                draw.arc((mx - radius, my - radius, mx + radius, my + radius), 0, int(rng.integers(190, 360)), fill=mark, width=3)
            else:
                draw.line((mx - radius, my + 5, mx + radius, my - 4), fill=mark, width=3)
        if kind != "empty":
            x, y = (cx + int(rng.integers(-22, 23)), cy + int(rng.integers(-22, 23)))
            muted = rng.random() < .17
            shade = tuple(max(0, int(v * rng.uniform(.76, .96))) for v in fill) if muted else (71, 77, 81)
            draw_part(image, kind, x, y, int(rng.integers(7, 18)), float(rng.uniform(0, 360)), shade, muted)
    pixels = np.asarray(image, dtype=np.float32)
    gx = np.linspace(-1, 1, SIZE[0])[None, :, None]
    gy = np.linspace(-1, 1, SIZE[1])[:, None, None]
    pixels *= 1 + direction * (gx * .19 + gy * .08)
    pixels += rng.normal(0, noise, (SIZE[1], SIZE[0], 1))
    return Image.fromarray(pixels.clip(0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(blur))


def generate(root):
    for split, (first, sessions, frames) in SPLITS.items():
        folder = root / split
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["image", "source", *(slot_name(i) for i in range(6))])
            for seed in range(first, first + sessions):
                rng = np.random.default_rng(seed)
                source = f"session-{seed}"
                scene = (PALETTES[seed % len(PALETTES)], rng.choice([-1, 1]), rng.uniform(.1, 1.1),
                         rng.uniform(1.2, 4.2), rng.uniform(.15, .53))
                for index in range(frames):
                    if index == 0:
                        labels = [str(rng.choice(PARTS)) for _ in CENTERS]
                    else:
                        labels = ["empty" if rng.random() < .32 else str(rng.choice(PARTS)) for _ in CENTERS]
                    image = render_tray(rng, scene, labels)
                    filename = f"{source}-{index:02d}.jpg"
                    image.save(folder / filename, quality=86, subsampling=0)
                    writer.writerow([filename, source, *labels])
        print(f"{split}: {sessions * frames} trays, {sessions} sources")


def rows(root, split):
    folder = root / split
    with (folder / "manifest.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            yield folder / row["image"], row["source"], [row[slot_name(i)] for i in range(6)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "dataset")
    generate(parser.parse_args().output)
